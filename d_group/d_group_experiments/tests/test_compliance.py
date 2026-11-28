"""Automated compliance, anti-leakage, contract parity, T+1/fee, and determinism tests."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
import torch

D_GROUP_ROOT = Path(__file__).resolve().parents[2]
ML_REPO_ROOT = D_GROUP_ROOT.parent
if not (ML_REPO_ROOT / "config" / "strategy_frozen.json").is_file():
    ML_REPO_ROOT = Path(os.environ.get("ML_REPO_ROOT", "/tmp/Machine-Learning")).resolve()
BASELINES_DIR = D_GROUP_ROOT / "baselines"
if str(ML_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_REPO_ROOT))
if str(D_GROUP_ROOT) not in sys.path:
    sys.path.insert(0, str(D_GROUP_ROOT))

from backtest_baselines import Fees  # noqa: E402
from src.features import build_features  # noqa: E402
from d_group_experiments.anti_leakage import (  # noqa: E402
    HARD_CUTOFF_DATE,
    assert_max_date_cutoff,
    verify_frozen_assets,
)
from d_group_experiments.backtest_eval import (  # noqa: E402
    evaluate_benchmarks_on_window,
    evaluate_single_backtest,
    load_frozen_strategy,
)
from d_group_experiments.data_pipeline import (  # noqa: E402
    LIGHTGBM_FEATURES,
    RIDGE_FEATURES,
    build_fold_calendar,
    build_seq64,
    fit_scaler_and_transform,
    load_clean_prices,
    make_purged_inner_split,
    prepare_all_data,
)
from d_group_experiments.ensembles_calibration import (  # noqa: E402
    _online_hedge_and_exp3s,
    _solve_simplex_ridge,
)
from d_group_experiments.models_core import InputOnlyRevIN, resolve_torch_device  # noqa: E402


def test_date_cutoff_and_frozen_sha256() -> None:
    verified = verify_frozen_assets(ML_REPO_ROOT)
    assert len(verified) == 4
    prices = load_clean_prices(ML_REPO_ROOT)
    assert prices.index.max() == HARD_CUTOFF_DATE
    assert len(prices) == 3729

    with pytest.raises(AssertionError, match="LEAKAGE DETECTED"):
        assert_max_date_cutoff(pd.DatetimeIndex(["2025-10-10", "2025-10-11"]))


def test_exact_match_folds_csv() -> None:
    prices = load_clean_prices(ML_REPO_ROOT)
    cal = build_fold_calendar(prices)
    expected = pd.read_csv(BASELINES_DIR / "folds.csv", encoding="utf-8-sig")

    assert list(cal["fold"]) == ["2022", "2023", "2024", "2025"]
    assert list(cal["train_rows"]) == [2796, 3038, 3280, 3522]
    assert list(cal["eval_rows"]) == [240, 240, 240, 182]

    for col in ("train_rows", "eval_rows"):
        assert list(cal[col]) == list(expected[col])
    for col in (
        "train_signal_first",
        "train_signal_last",
        "train_label_end_last",
        "eval_signal_first",
        "eval_signal_last",
        "eval_label_end_last",
        "backtest_start",
        "backtest_end",
    ):
        got = pd.to_datetime(cal[col]).dt.strftime("%Y-%m-%d").tolist()
        exp = expected[col].astype(str).tolist()
        assert got == exp, f"Mismatch on {col}: {got} vs {exp}"


def test_exact_match_preprocessing_json() -> None:
    prices = load_clean_prices(ML_REPO_ROOT)
    feats = build_features(prices)
    fit_dates = feats.loc["2010-07-02":"2024-10-08"].index
    assert len(fit_dates) == 3464

    _, recipe_ridge = fit_scaler_and_transform(feats, RIDGE_FEATURES, fit_dates)
    _, recipe_lgbm = fit_scaler_and_transform(feats, LIGHTGBM_FEATURES, fit_dates)

    preproc = json.loads((ML_REPO_ROOT / "dataset/revised/preprocessing.json").read_text(encoding="utf-8"))
    assert recipe_ridge["columns"] == preproc["ridge"]["columns"]
    assert recipe_lgbm["columns"] == preproc["lightgbm_columns"]
    for key in ("clip_lower", "clip_upper", "mean", "scale"):
        for col in RIDGE_FEATURES:
            assert np.isclose(recipe_ridge[key][col], preproc["ridge"][key][col], rtol=0, atol=1e-10)


def test_exact_match_validation_summary_benchmarks() -> None:
    prices = load_clean_prices(ML_REPO_ROOT)
    bm = evaluate_benchmarks_on_window(prices, pd.Timestamp("2024-10-11"), pd.Timestamp("2025-10-10"))

    val_summary = pd.read_csv(BASELINES_DIR / "validation_summary.csv", encoding="utf-8-sig")

    for bm_name in ("buy_hold", "dual_ma"):
        exp_row = val_summary.loc[val_summary["strategy"] == bm_name].iloc[0]
        got_m, _ = bm[bm_name]
        for metric_col in ("final_equity", "total_return", "max_drawdown", "sharpe_rf0", "cumulative_turnover", "total_fees"):
            assert np.isclose(got_m[metric_col], float(exp_row[metric_col]), rtol=0, atol=1e-9), (
                f"{bm_name}.{metric_col}: {got_m[metric_col]} vs {exp_row[metric_col]}"
            )


def test_inner_purge_embargo_and_seq64_causality() -> None:
    data = prepare_all_data(ML_REPO_ROOT)
    t_cal = data.prices.index
    for fold in data.outer_folds + [data.val_2024_2025]:
        inner = make_purged_inner_split(
            fold.train_dates, data.targets["return_end_date"], t_cal, val_len=252, embargo_days=5
        )
        val_first = inner.val_dates[0]
        train_last = inner.train_dates[-1]
        assert data.targets.loc[inner.train_dates, "return_end_date"].max() < val_first
        gap = int(t_cal.get_loc(val_first)) - int(t_cal.get_loc(train_last))
        assert gap >= 8, f"Expected gap >= 8 (>=7 skipped days), got {gap}"

    # seq64 causality test on Fold 2022
    f22 = data.outer_folds[0]
    scaled, _ = fit_scaler_and_transform(
        data.features, LIGHTGBM_FEATURES, f22.train_dates, max_transform_date=f22.eval_dates[-1]
    )
    w_tr, p_tr, d_tr = build_seq64(scaled, f22.train_dates, lookback=64)
    assert int(p_tr.min()) >= 83
    assert d_tr[0] >= pd.Timestamp("2010-10-11")
    assert np.isfinite(w_tr).all()

    # Mutating future rows after a target signal date must leave its seq64 window identical
    target_date = f22.eval_dates[10]
    w_before, _, _ = build_seq64(scaled, pd.DatetimeIndex([target_date]), lookback=64)
    scaled_corrupt = scaled.copy()
    scaled_corrupt.loc[scaled_corrupt.index > target_date] = 999.0
    w_after, _, _ = build_seq64(scaled_corrupt, pd.DatetimeIndex([target_date]), lookback=64)
    assert np.array_equal(w_before, w_after)


def test_input_only_revin_batch_and_future_invariance() -> None:
    revin = InputOnlyRevIN(num_features=16, affine=True)
    revin.eval()
    x1 = torch.randn(4, 64, 16)
    x2 = x1.clone()
    x2[1:] += 100.0  # Perturb other samples in batch
    out1 = revin(x1)
    out2 = revin(x2)
    assert torch.allclose(out1[0], out2[0], atol=0.0, rtol=0.0)


def test_online_hedge_and_exp3s_two_day_lag_causality() -> None:
    dates = pd.date_range("2024-01-02", periods=20, freq="B")
    rng = np.random.default_rng(7)
    oof_dates = pd.date_range("2023-01-02", periods=60, freq="B")
    oof_df = pd.DataFrame(rng.normal(0, 0.01, (60, 4)), index=oof_dates, columns=["a", "b", "c", "d"])
    y_oof = pd.Series(rng.normal(0, 0.015, 60), index=oof_dates)
    eval_df = pd.DataFrame(rng.normal(0, 0.01, (20, 4)), index=dates, columns=["a", "b", "c", "d"])
    y_eval_1 = pd.Series(rng.normal(0, 0.015, 20), index=dates)
    ret_ends = pd.Series(dates + pd.offsets.BDay(2), index=dates)

    h1, e1 = _online_hedge_and_exp3s(oof_df, y_oof, eval_df, y_eval_1, ret_ends)

    # Check day t=10: mutating y_eval from t-1=9 onward MUST NOT change predictions at <= t=10!
    t_check = 10
    y_eval_2 = y_eval_1.copy()
    y_eval_2.iloc[t_check - 1 :] = 0.99  # huge future mutation on t-1 and t+
    h2, e2 = _online_hedge_and_exp3s(oof_df, y_oof, eval_df, y_eval_2, ret_ends)

    assert np.allclose(h1.iloc[: t_check + 1], h2.iloc[: t_check + 1], atol=0.0, rtol=0.0)
    assert np.allclose(e1.iloc[: t_check + 1], e2.iloc[: t_check + 1], atol=0.0, rtol=0.0)


def test_t1_and_fee_rules_and_empty_trades_guard() -> None:
    prices = load_clean_prices(ML_REPO_ROOT)
    start, end = pd.Timestamp("2024-10-11"), pd.Timestamp("2024-11-15")
    days = prices.loc[start:end].index
    # Always zero prediction -> 0 trades -> tests empty trades guard
    zero_pred = pd.Series(0.0, index=days[:-2])
    cfg, _ = load_frozen_strategy(ML_REPO_ROOT)
    from src.strategy import CostAwareStrategy

    met, _, fills = evaluate_single_backtest(prices, zero_pred, start, end, CostAwareStrategy(cfg, Fees()))
    assert len(fills) == 0
    assert met["cumulative_turnover"] == 0.0
    assert met["total_fees"] == 0.0
    assert np.isclose(met["final_equity"], 100000.0)

    # Positive then negative prediction -> tests exact fee structure (min 5 RMB, 0.0003 comm, 1e-5 transfer, 5e-4 stamp)
    alt_pred = pd.Series([-0.01 if i % 2 else 0.02 for i in range(len(days[:-2]))], index=days[:-2])
    _, _, fills_alt = evaluate_single_backtest(
        prices, alt_pred, start, end, lambda _h, p, _a: float(p > 0.0), Fees()
    )
    assert len(fills_alt) >= 2
    for _, tr in fills_alt.iterrows():
        exp_comm = max(tr["notional"] * 0.0003, 5.0)
        exp_trans = tr["notional"] * 0.00001
        exp_stamp = tr["notional"] * 0.0005 if tr["side"] == "SELL" else 0.0
        assert np.isclose(tr["commission"], exp_comm, atol=1e-10)
        assert np.isclose(tr["transfer_fee"], exp_trans, atol=1e-10)
        assert np.isclose(tr["stamp_tax"], exp_stamp, atol=1e-10)
        assert tr["trade_date"] > tr["signal_date"]
    # Verify T+1: every sell trade_date > immediately preceding buy trade_date
    last_buy_dt = None
    for _, tr in fills_alt.iterrows():
        if tr["side"] == "BUY":
            last_buy_dt = tr["trade_date"]
        elif last_buy_dt is not None:
            assert tr["trade_date"] > last_buy_dt


def test_simplex_ridge_non_uniform_convergence() -> None:
    rng = np.random.default_rng(123)
    n = 800
    y = rng.normal(0.0, 0.02, size=n)  # O(1e-4) variance return scale
    y_m0 = 0.35 * y + rng.normal(0.0, 0.015, size=n)
    y_noise = rng.normal(0.0, 0.02, size=(n, 3))
    Y = np.column_stack([y_m0, y_noise])

    w = _solve_simplex_ridge(Y, y, l2_reg=1e-2)
    assert not np.allclose(w, 0.25)
    assert abs(w.sum() - 1.0) < 1e-9
    assert np.all(w >= -1e-12)
    assert w[0] > float(np.max(w[1:]))


def test_end_to_end_determinism_fast_smoke(tmp_path: Path) -> None:
    out1 = tmp_path / "run1"
    out2 = tmp_path / "run2"
    cmd_base = [
        sys.executable,
        "-m",
        "d_group_experiments.run_all_experiments",
        "--device",
        "cpu",
        "--seed",
        "42",
        "--fast-smoke",
    ]
    env = {"PYTHONPATH": f"{ML_REPO_ROOT}:{D_GROUP_ROOT}", "PATH": os.environ.get("PATH", "/usr/bin:/bin:/opt/homebrew/bin")}
    subprocess.run([*cmd_base, "--output-dir", str(out1)], check=True, env=env)
    subprocess.run([*cmd_base, "--output-dir", str(out2)], check=True, env=env)

    df1 = pd.read_csv(out1 / "fold_comparison.csv")
    df2 = pd.read_csv(out2 / "fold_comparison.csv")
    assert df1.shape == df2.shape
    num_cols = df1.select_dtypes(include=[np.number]).columns
    assert np.allclose(df1[num_cols].fillna(0.0), df2[num_cols].fillna(0.0), rtol=0, atol=1e-10)
    assert (out1 / "dsr_pbo_diagnostics.json").exists()
    assert (out1 / "risk_ablation.csv").exists()
    assert (out1 / "val_2024_2025_comparison.csv").exists()
    manifest = json.loads((out1 / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["cutoff_verified"] is True
    assert manifest["max_price_date"] <= "2025-10-10"
