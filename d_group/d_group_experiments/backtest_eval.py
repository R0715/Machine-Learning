"""Backtest wrapper (sign & frozen CostAwareStrategy), risk ablations, DSR, CSCV PBO, and Member D gate."""

from __future__ import annotations

from dataclasses import replace
from itertools import combinations
from pathlib import Path
import sys
from typing import Any, Mapping

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, norm, skew, spearmanr

from d_group_experiments import ML_REPO_ROOT  # noqa: F401

from backtest_baselines import Fees  # noqa: E402
from backtest_research import load_frozen_config  # noqa: E402
from src.backtest import benchmark_weights  # noqa: E402
from src.config import Config  # noqa: E402
from src.strategy import CostAwareStrategy, StrategyConfig  # noqa: E402
from src.weighted_backtest import run_backtest  # noqa: E402

from d_group_experiments.anti_leakage import assert_max_date_cutoff  # noqa: E402


def sign_policy(_history: pd.DataFrame, prediction: float, _account: dict[str, Any]) -> float:
    return float(prediction > 0.0)


def target_policy(_history: pd.DataFrame, target: float, _account: dict[str, Any]) -> float:
    return float(target)


def compute_forecast_metrics(forecast: pd.Series, actual: pd.Series) -> dict[str, Any]:
    scored = forecast.loc[actual.index].to_numpy(dtype=np.float64)
    y = actual.to_numpy(dtype=np.float64)
    if np.std(scored) > 1e-12 and np.std(y) > 1e-12:
        pearson_ic = float(np.corrcoef(scored, y)[0, 1])
        rank_ic = float(spearmanr(scored, y).statistic)
    else:
        pearson_ic = 0.0
        rank_ic = 0.0
    return {
        "scored_rows": len(scored),
        "rmse_trade": float(np.sqrt(np.mean((scored - y) ** 2))),
        "rmse_zero_trade": float(np.sqrt(np.mean(y ** 2))),
        "direction_accuracy": float((np.sign(scored) == np.sign(y)).mean()),
        "pearson_ic": pearson_ic,
        "rank_ic": rank_ic,
    }


def _safe_turnover(trades: pd.DataFrame) -> float:
    if trades.empty:
        return 0.0
    opening_equity = trades["cash_after"] + trades["units_after"] * trades["price"] + trades["total_fee"]
    return float((trades["notional"] / opening_equity).sum())


def evaluate_single_backtest(
    prices: pd.DataFrame,
    predictions: pd.Series,
    start: pd.Timestamp,
    end: pd.Timestamp,
    policy: Any,
    fees: Fees = Fees(),
    initial_cash: float = 100000.0,
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    """Run weighted_backtest.run_backtest with full causal prices (<= 2025-10-10) and empty-trade guard."""
    assert_max_date_cutoff(prices.index, label="backtest_prices")
    assert_max_date_cutoff([start, end], label="backtest_window")
    metrics, daily, fills = run_backtest(
        prices=prices,
        predictions=predictions,
        start=start,
        end=end,
        policy=policy,
        initial_cash=initial_cash,
        fees=fees,
    )
    metrics["mean_close_weight"] = float(daily["current_weight"].iloc[1:].mean())
    metrics["cumulative_turnover"] = _safe_turnover(fills)
    return metrics, daily, fills


def evaluate_benchmarks_on_window(
    prices: pd.DataFrame,
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> dict[str, tuple[dict[str, Any], pd.DataFrame]]:
    days = prices.loc[start:end].index
    bm = benchmark_weights(prices, Config())
    results: dict[str, tuple[dict[str, Any], pd.DataFrame]] = {}
    for name, target in bm.items():
        metrics, daily, _ = evaluate_single_backtest(
            prices=prices,
            predictions=target.loc[days[:-1]],
            start=start,
            end=end,
            policy=target_policy,
        )
        results[name] = (metrics, daily)
    return results


def evaluate_prediction_on_window(
    prices: pd.DataFrame,
    prediction: pd.Series,
    y_true: pd.Series,
    start: pd.Timestamp,
    end: pd.Timestamp,
    strategy_config: StrategyConfig,
) -> dict[str, tuple[dict[str, Any], pd.DataFrame]]:
    """Evaluate a forecast under both 'sign' and 'frozen' policies."""
    scoring = compute_forecast_metrics(prediction, y_true.loc[prediction.index])
    out: dict[str, tuple[dict[str, Any], pd.DataFrame]] = {}
    for strat_name, policy in (
        ("sign", sign_policy),
        ("frozen", CostAwareStrategy(strategy_config, Fees())),
    ):
        metrics, daily, _ = evaluate_single_backtest(
            prices=prices,
            predictions=prediction,
            start=start,
            end=end,
            policy=policy,
        )
        metrics.update(scoring)
        out[strat_name] = (metrics, daily)
    return out


# ---------------------------------------------------------------------------
# F8: Deflated Sharpe Ratio (DSR) & CSCV PBO
# ---------------------------------------------------------------------------

def compute_deflated_sharpe_ratios(
    returns_matrix: pd.DataFrame,
) -> dict[str, Any]:
    """Compute Deflated Sharpe Ratio (Bailey & Lopez de Prado 2014) across all N trials."""
    T, N = returns_matrix.shape
    if T < 10 or N < 2:
        raise ValueError(f"Need T>=10 and N>=2 for DSR, got T={T}, N={N}")

    daily_srs: dict[str, float] = {}
    skews: dict[str, float] = {}
    ekurts: dict[str, float] = {}
    for col in returns_matrix.columns:
        r = returns_matrix[col].to_numpy(dtype=np.float64)
        sd = float(np.std(r, ddof=1))
        sr = float(np.mean(r) / sd) if sd > 1e-12 else 0.0
        daily_srs[col] = sr
        if sd > 1e-12:
            skews[col] = float(skew(r, bias=False))
            ekurts[col] = float(kurtosis(r, fisher=True, bias=False))
        else:
            skews[col] = 0.0
            ekurts[col] = 0.0

    sr_vals = np.array(list(daily_srs.values()), dtype=np.float64)
    v_sr = float(np.var(sr_vals, ddof=1))
    gamma_em = 0.5772156649
    sr0_daily = float(
        np.sqrt(max(v_sr, 0.0))
        * (
            (1.0 - gamma_em) * norm.ppf(1.0 - 1.0 / N)
            + gamma_em * norm.ppf(1.0 - 1.0 / (N * np.e))
        )
    )

    per_trial: dict[str, dict[str, float]] = {}
    for col in returns_matrix.columns:
        sr = daily_srs[col]
        g3 = skews[col]
        k4 = ekurts[col]
        var_sr = max(1.0 - g3 * sr + ((k4 + 2.0) / 4.0) * (sr ** 2), 1e-12) / (T - 1)
        sigma_sr = float(np.sqrt(var_sr))
        dsr = float(norm.cdf((sr - sr0_daily) / sigma_sr))
        per_trial[col] = {
            "sharpe_daily": sr,
            "sharpe_ann": float(sr * np.sqrt(252.0)),
            "skew": g3,
            "excess_kurtosis": k4,
            "sigma_sr": sigma_sr,
            "dsr": dsr,
        }

    return {
        "n_trials": int(N),
        "t_days": int(T),
        "sr0_daily": sr0_daily,
        "sr0_annualized": float(sr0_daily * np.sqrt(252.0)),
        "v_sr_daily": v_sr,
        "trials": per_trial,
    }


def compute_cscv_pbo(returns_matrix: pd.DataFrame, n_blocks: int = 12) -> dict[str, Any]:
    """Compute CSCV Probability of Backtest Overfitting (Bailey et al. 2017) with S=12 (924 splits)."""
    M = returns_matrix.to_numpy(dtype=np.float64)
    T, N = M.shape
    if N < 2:
        raise ValueError("Need at least 2 strategies for CSCV PBO.")
    blocks = np.array_split(np.arange(T), n_blocks)
    half = n_blocks // 2
    all_idx = set(range(n_blocks))

    logits: list[float] = []
    is_best_sharpes: list[float] = []
    oos_selected_sharpes: list[float] = []

    def _sharpe_vec(sub: np.ndarray) -> np.ndarray:
        mu = sub.mean(axis=0)
        sd = sub.std(axis=0, ddof=1)
        return np.where(sd > 1e-12, mu / sd * np.sqrt(252.0), 0.0)

    for is_combo in combinations(range(n_blocks), half):
        oos_combo = sorted(all_idx - set(is_combo))
        is_rows = np.concatenate([blocks[b] for b in is_combo])
        oos_rows = np.concatenate([blocks[b] for b in oos_combo])
        sr_is = _sharpe_vec(M[is_rows])
        sr_oos = _sharpe_vec(M[oos_rows])

        best_idx = int(np.argmax(sr_is))
        is_best_sharpes.append(float(sr_is[best_idx]))
        oos_selected_sharpes.append(float(sr_oos[best_idx]))

        # Relative rank of IS winner's OOS Sharpe in (0, 1)
        sel_oos = sr_oos[best_idx]
        rank = float(np.sum(sr_oos < sel_oos) + 0.5 * np.sum(sr_oos == sel_oos) + 0.5)
        omega = float(np.clip(rank / (N + 1.0), 1e-6, 1.0 - 1e-6))
        logits.append(float(np.log(omega / (1.0 - omega))))

    logits_arr = np.asarray(logits, dtype=np.float64)
    pbo = float(np.mean(logits_arr < 0.0))
    corr = (
        float(spearmanr(is_best_sharpes, oos_selected_sharpes).statistic)
        if np.std(is_best_sharpes) > 1e-12 and np.std(oos_selected_sharpes) > 1e-12
        else 0.0
    )
    return {
        "n_blocks": int(n_blocks),
        "n_splits": len(logits),
        "n_trials": int(N),
        "t_days": int(T),
        "pbo": pbo,
        "median_logit": float(np.median(logits_arr)),
        "mean_logit": float(np.mean(logits_arr)),
        "is_best_vs_oos_rank_corr": corr,
    }


# ---------------------------------------------------------------------------
# F9: Single-Rule Frozen Strategy Diagnostic Ablations (In-Memory Only)
# ---------------------------------------------------------------------------

def get_risk_ablation_configs(base_config: StrategyConfig) -> dict[str, StrategyConfig]:
    """Create valid StrategyConfig single-rule ablations in memory without altering strategy_frozen.json."""
    return {
        "frozen_ref": base_config,
        "no_drawdown_stop": replace(base_config, drawdown_stop=0.999999),
        "cooldown_1": replace(base_config, cooldown_sessions=1),
        "risk_aversion_1": replace(base_config, risk_aversion=1.0),
        "risk_aversion_10": replace(base_config, risk_aversion=10.0),
        "cost_aversion_0.01": replace(base_config, cost_aversion=0.01),
    }


def export_compatible_prediction_csv(
    path: Path,
    prediction: pd.Series,
    targets: pd.DataFrame,
) -> None:
    """Export prediction CSV compatible with experiment_d.py compare schema."""
    assert_max_date_cutoff(prediction.index, label=f"export_{path.name}")
    idx = prediction.index
    t_sub = targets.loc[idx]
    assert_max_date_cutoff(t_sub["return_end_date"], label=f"export_end_{path.name}")
    frame = pd.DataFrame(
        {
            "date": idx.strftime("%Y-%m-%d"),
            "return_start_date": pd.to_datetime(t_sub["return_start_date"]).dt.strftime("%Y-%m-%d"),
            "return_end_date": pd.to_datetime(t_sub["return_end_date"]).dt.strftime("%Y-%m-%d"),
            "y_true_ret": t_sub["trade_ret"].to_numpy(dtype=np.float64),
            "pred_trade_ret": prediction.to_numpy(dtype=np.float64),
        }
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, encoding="utf-8-sig")


def load_frozen_strategy(repo_root: Path = ML_REPO_ROOT) -> tuple[StrategyConfig, dict[str, Any]]:
    return load_frozen_config(repo_root / "config/strategy_frozen.json")
