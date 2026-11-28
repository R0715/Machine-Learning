"""Deterministic CLI runner for the full ChiNext 399006 D-group ablation suite (F1-F9)."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import sys
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd
import scipy
import sklearn
import torch
import lightgbm

from d_group_experiments import ML_REPO_ROOT

from d_group_experiments.anti_leakage import (  # noqa: E402
    HARD_CUTOFF_STR,
    assert_max_date_cutoff,
    assert_purged_split,
)
from d_group_experiments.backtest_eval import (  # noqa: E402
    compute_cscv_pbo,
    compute_deflated_sharpe_ratios,
    evaluate_benchmarks_on_window,
    evaluate_prediction_on_window,
    evaluate_single_backtest,
    export_compatible_prediction_csv,
    get_risk_ablation_configs,
    load_frozen_strategy,
)
from d_group_experiments.data_pipeline import (  # noqa: E402
    LIGHTGBM_FEATURES,
    RIDGE_FEATURES,
    FoldSpec,
    PreparedData,
    build_seq64,
    fit_scaler_and_transform,
    make_purged_inner_split,
    prepare_all_data,
)
from d_group_experiments.ensembles_calibration import (  # noqa: E402
    build_all_ensembles,
    causal_signal_calibration,
    compute_exp_decay_weights,
    disagreement_uncertainty_shrinkage,
    meta_labeling_filter,
    run_periodic_sequence,
    run_periodic_tabular,
)
from d_group_experiments.models_core import (  # noqa: E402
    compute_floored_vol,
    compute_wls_weights,
    fit_predict_lgbm,
    fit_predict_ridge,
    fit_predict_sequence,
    resolve_torch_device,
)

RESULTS_DIR_DEFAULT = Path(__file__).resolve().parent / "results"
FAMILIES = ("ridge", "lightgbm", "tqnet", "patchtst")


def _fit_single_fold_baselines(
    fold: FoldSpec,
    data: PreparedData,
    device: torch.device,
    batch_size: int,
    seed: int,
    fast_smoke: bool,
) -> dict[str, pd.Series]:
    """Fit F2 baselines (Ridge, LightGBM, TQNet, PatchTST) strictly on fold.train_dates."""
    assert_purged_split(
        fold.train_dates,
        data.targets["return_end_date"],
        fold.eval_dates[0],
        min_purge_days=2,
        embargo_days=0,
        trading_calendar=data.prices.index,
        label=f"f2_{fold.name}",
    )
    preds: dict[str, pd.Series] = {}

    # Ridge (13 cols, full outer train)
    scaled_r, _ = fit_scaler_and_transform(
        data.features, RIDGE_FEATURES, fold.train_dates, max_transform_date=fold.eval_dates[-1]
    )
    p_ridge = fit_predict_ridge(
        scaled_r.loc[fold.train_dates].to_numpy(dtype=np.float64),
        data.targets.loc[fold.train_dates, "trade_ret"].to_numpy(dtype=np.float64),
        scaled_r.loc[fold.eval_dates].to_numpy(dtype=np.float64),
        seed=seed,
    )
    preds["ridge"] = pd.Series(p_ridge, index=fold.eval_dates, dtype=np.float64)

    # Inner purged+embargoed split for LightGBM, TQNet, PatchTST
    inner = make_purged_inner_split(
        fold.train_dates, data.targets["return_end_date"], data.prices.index, val_len=252, embargo_days=5
    )
    scaled_l, _ = fit_scaler_and_transform(
        data.features, LIGHTGBM_FEATURES, inner.train_dates, max_transform_date=fold.eval_dates[-1]
    )
    p_lgb, _ = fit_predict_lgbm(
        scaled_l.loc[inner.train_dates].to_numpy(dtype=np.float64),
        data.targets.loc[inner.train_dates, "trade_ret"].to_numpy(dtype=np.float64),
        scaled_l.loc[inner.val_dates].to_numpy(dtype=np.float64),
        data.targets.loc[inner.val_dates, "trade_ret"].to_numpy(dtype=np.float64),
        scaled_l.loc[fold.eval_dates].to_numpy(dtype=np.float64),
        seed=seed,
    )
    preds["lightgbm"] = pd.Series(p_lgb, index=fold.eval_dates, dtype=np.float64)

    x_tr, p_tr, d_tr = build_seq64(scaled_l, inner.train_dates, lookback=64)
    x_va, p_va, d_va = build_seq64(scaled_l, inner.val_dates, lookback=64)
    x_ev, p_ev, d_ev = build_seq64(scaled_l, fold.eval_dates, lookback=64)
    if not d_ev.equals(fold.eval_dates):
        raise AssertionError(f"Fold {fold.name} eval lost rows in seq64.")

    y_tr = data.targets.loc[d_tr, "trade_ret"].to_numpy(dtype=np.float64)
    y_va = data.targets.loc[d_va, "trade_ret"].to_numpy(dtype=np.float64)

    for m_name, def_ep in (("tqnet", 20), ("patchtst", 15)):
        out = fit_predict_sequence(
            m_name,
            x_tr,
            p_tr,
            y_tr,
            x_va,
            p_va,
            y_va,
            x_ev,
            p_ev,
            device=device,
            seed=seed,
            batch_size=batch_size,
            max_epochs=2 if fast_smoke else def_ep,
            patience=2 if fast_smoke else 4,
        )
        preds[m_name] = pd.Series(out.eval_pred, index=fold.eval_dates, dtype=np.float64)

    return preds


def _run_all_fold_variants(
    fold: FoldSpec,
    data: PreparedData,
    device: torch.device,
    batch_size: int,
    seed: int,
    fast_smoke: bool,
    best_half_life: int,
) -> dict[str, tuple[str, pd.Series]]:
    """Run all single-model variants F2, F3, F4, F5, F6, F9(7B, 7C) on one FoldSpec.

    Returns mapping: variant_name -> (family, pd.Series).
    """
    variants: dict[str, tuple[str, pd.Series]] = {}
    t_cal = data.prices.index
    y_all = data.targets["trade_ret"]
    y_close_all = data.targets["close_ret"]

    inner = make_purged_inner_split(
        fold.train_dates, data.targets["return_end_date"], t_cal, val_len=252, embargo_days=5
    )

    # Pre-scale common views
    scaled_r_full, _ = fit_scaler_and_transform(
        data.features, RIDGE_FEATURES, fold.train_dates, max_transform_date=fold.eval_dates[-1]
    )
    xr_tr_full = scaled_r_full.loc[fold.train_dates].to_numpy(dtype=np.float64)
    yr_tr_full = y_all.loc[fold.train_dates].to_numpy(dtype=np.float64)
    ycr_tr_full = y_close_all.loc[fold.train_dates].to_numpy(dtype=np.float64)
    xr_ev = scaled_r_full.loc[fold.eval_dates].to_numpy(dtype=np.float64)

    scaled_l_in, _ = fit_scaler_and_transform(
        data.features, LIGHTGBM_FEATURES, inner.train_dates, max_transform_date=fold.eval_dates[-1]
    )
    xl_tr = scaled_l_in.loc[inner.train_dates].to_numpy(dtype=np.float64)
    yl_tr = y_all.loc[inner.train_dates].to_numpy(dtype=np.float64)
    xl_va = scaled_l_in.loc[inner.val_dates].to_numpy(dtype=np.float64)
    yl_va = y_all.loc[inner.val_dates].to_numpy(dtype=np.float64)
    xl_ev = scaled_l_in.loc[fold.eval_dates].to_numpy(dtype=np.float64)

    x_tr_seq, p_tr_seq, d_tr_seq = build_seq64(scaled_l_in, inner.train_dates, lookback=64)
    x_va_seq, p_va_seq, d_va_seq = build_seq64(scaled_l_in, inner.val_dates, lookback=64)
    x_ev_seq, p_ev_seq, d_ev_seq = build_seq64(scaled_l_in, fold.eval_dates, lookback=64)
    if not d_ev_seq.equals(fold.eval_dates):
        raise AssertionError(f"Fold {fold.name} eval lost rows in seq64.")

    y_tr_seq = y_all.loc[d_tr_seq].to_numpy(dtype=np.float64)
    yc_tr_seq = y_close_all.loc[d_tr_seq].to_numpy(dtype=np.float64)
    y_va_seq = y_all.loc[d_va_seq].to_numpy(dtype=np.float64)

    def _seq_ep(model_name: str) -> tuple[int, int]:
        if fast_smoke:
            return 2, 2
        return (20 if model_name == "tqnet" else 15), 4

    # ------------------------------------------------------------------
    # F2 Baselines
    # ------------------------------------------------------------------
    p_f2_r = fit_predict_ridge(xr_tr_full, yr_tr_full, xr_ev, seed=seed)
    variants["f2_ridge"] = ("ridge", pd.Series(p_f2_r, index=fold.eval_dates))

    p_f2_l, _ = fit_predict_lgbm(xl_tr, yl_tr, xl_va, yl_va, xl_ev, seed=seed)
    variants["f2_lightgbm"] = ("lightgbm", pd.Series(p_f2_l, index=fold.eval_dates))

    ep_tq, pat_tq = _seq_ep("tqnet")
    out_f2_tq = fit_predict_sequence(
        "tqnet", x_tr_seq, p_tr_seq, y_tr_seq, x_va_seq, p_va_seq, y_va_seq, x_ev_seq, p_ev_seq,
        device=device, seed=seed, batch_size=batch_size, max_epochs=ep_tq, patience=pat_tq,
    )
    variants["f2_tqnet"] = ("tqnet", pd.Series(out_f2_tq.eval_pred, index=fold.eval_dates))

    ep_pt, pat_pt = _seq_ep("patchtst")
    out_f2_pt = fit_predict_sequence(
        "patchtst", x_tr_seq, p_tr_seq, y_tr_seq, x_va_seq, p_va_seq, y_va_seq, x_ev_seq, p_ev_seq,
        device=device, seed=seed, batch_size=batch_size, max_epochs=ep_pt, patience=pat_pt,
    )
    variants["f2_patchtst"] = ("patchtst", pd.Series(out_f2_pt.eval_pred, index=fold.eval_dates))

    # ------------------------------------------------------------------
    # F3: Volatility Standardization (Dir 1)
    # ------------------------------------------------------------------
    for vol_tag, vol_col in (("vol20", "ret_vol_20"), ("ewma", "ewma_vol_20")):
        vol_s = data.volatilities[vol_col]
        vr_tr = compute_floored_vol(vol_s, fold.train_dates, fold.train_dates)
        vr_ev = compute_floored_vol(vol_s, fold.train_dates, fold.eval_dates)
        variants[f"f3_{vol_tag}_ridge"] = (
            "ridge",
            pd.Series(
                fit_predict_ridge(xr_tr_full, yr_tr_full, xr_ev, vol_train=vr_tr, vol_eval=vr_ev, seed=seed),
                index=fold.eval_dates,
            ),
        )

        vl_tr = compute_floored_vol(vol_s, inner.train_dates, inner.train_dates)
        vl_va = compute_floored_vol(vol_s, inner.train_dates, inner.val_dates)
        vl_ev = compute_floored_vol(vol_s, inner.train_dates, fold.eval_dates)
        pl, _ = fit_predict_lgbm(
            xl_tr, yl_tr, xl_va, yl_va, xl_ev, vol_train=vl_tr, vol_val=vl_va, vol_eval=vl_ev, seed=seed
        )
        variants[f"f3_{vol_tag}_lightgbm"] = ("lightgbm", pd.Series(pl, index=fold.eval_dates))

        vs_tr = compute_floored_vol(vol_s, d_tr_seq, d_tr_seq)
        vs_va = compute_floored_vol(vol_s, d_tr_seq, d_va_seq)
        vs_ev = compute_floored_vol(vol_s, d_tr_seq, d_ev_seq)
        for m_name, (ep, pat) in (("tqnet", (ep_tq, pat_tq)), ("patchtst", (ep_pt, pat_pt))):
            out_v = fit_predict_sequence(
                m_name, x_tr_seq, p_tr_seq, y_tr_seq, x_va_seq, p_va_seq, y_va_seq, x_ev_seq, p_ev_seq,
                device=device, seed=seed, batch_size=batch_size, max_epochs=ep, patience=pat,
                vol_train=vs_tr, vol_val=vs_va, vol_eval=vs_ev,
            )
            variants[f"f3_{vol_tag}_{m_name}"] = (m_name, pd.Series(out_v.eval_pred, index=fold.eval_dates))

    # WLS 1/sigma_t^2 sample weights (Ridge & LightGBM)
    wls_r = compute_wls_weights(data.volatilities["ret_vol_20"], fold.train_dates)
    variants["f3_wls_ridge"] = (
        "ridge",
        pd.Series(fit_predict_ridge(xr_tr_full, yr_tr_full, xr_ev, sample_weight=wls_r, seed=seed), index=fold.eval_dates),
    )
    wls_l = compute_wls_weights(data.volatilities["ret_vol_20"], inner.train_dates)
    pl_wls, _ = fit_predict_lgbm(xl_tr, yl_tr, xl_va, yl_va, xl_ev, sample_weight=wls_l, seed=seed)
    variants["f3_wls_lightgbm"] = ("lightgbm", pd.Series(pl_wls, index=fold.eval_dates))

    # Causal InputOnlyRevIN (TQNet & PatchTST)
    for m_name, (ep, pat) in (("tqnet", (ep_tq, pat_tq)), ("patchtst", (ep_pt, pat_pt))):
        out_rev = fit_predict_sequence(
            m_name, x_tr_seq, p_tr_seq, y_tr_seq, x_va_seq, p_va_seq, y_va_seq, x_ev_seq, p_ev_seq,
            device=device, seed=seed, batch_size=batch_size, max_epochs=ep, patience=pat,
            use_input_revin=True,
        )
        variants[f"f3_input_revin_{m_name}"] = (m_name, pd.Series(out_rev.eval_pred, index=fold.eval_dates))

    # ------------------------------------------------------------------
    # F4: Periodic & Rolling Retraining (Dir 2)
    # ------------------------------------------------------------------
    for fam in ("ridge", "lightgbm"):
        variants[f"f4_semi_annual_{fam}"] = (
            fam,
            run_periodic_tabular(
                fam, data.features, data.targets, data.usable_dates, t_cal, fold.eval_dates,
                step_days=126, seed=seed,
            ),
        )
        variants[f"f4_quarterly_{fam}"] = (
            fam,
            run_periodic_tabular(
                fam, data.features, data.targets, data.usable_dates, t_cal, fold.eval_dates,
                step_days=63, seed=seed,
            ),
        )
        for win in (504, 756, 1008):
            variants[f"f4_rolling{win}_{fam}"] = (
                fam,
                run_periodic_tabular(
                    fam, data.features, data.targets, data.usable_dates, t_cal, fold.eval_dates,
                    step_days=63, rolling_window=win, seed=seed,
                ),
            )

    for m_name in ("tqnet", "patchtst"):
        variants[f"f4_semi_annual_{m_name}"] = (
            m_name,
            run_periodic_sequence(
                m_name, data.features, data.targets, data.usable_dates, t_cal, fold.eval_dates,
                step_days=126, warm_start=True, device=device, batch_size=batch_size, seed=seed,
                fast_smoke=fast_smoke,
            ),
        )
        variants[f"f4_semi_annual_fresh_{m_name}"] = (
            m_name,
            run_periodic_sequence(
                m_name, data.features, data.targets, data.usable_dates, t_cal, fold.eval_dates,
                step_days=126, warm_start=False, device=device, batch_size=batch_size, seed=seed,
                fast_smoke=fast_smoke,
            ),
        )
        variants[f"f4_quarterly_{m_name}"] = (
            m_name,
            run_periodic_sequence(
                m_name, data.features, data.targets, data.usable_dates, t_cal, fold.eval_dates,
                step_days=63, warm_start=True, device=device, batch_size=batch_size, seed=seed,
                fast_smoke=fast_smoke,
            ),
        )

    # ------------------------------------------------------------------
    # F5: Time & Regime Weighting (Dir 3)
    # ------------------------------------------------------------------
    for h in (252, 504, 756, 1260):
        wt_r = compute_exp_decay_weights(len(fold.train_dates), half_life=h, floor=0.15)
        variants[f"f5_time_h{h}_ridge"] = (
            "ridge",
            pd.Series(fit_predict_ridge(xr_tr_full, yr_tr_full, xr_ev, sample_weight=wt_r, seed=seed), index=fold.eval_dates),
        )
        wt_l = compute_exp_decay_weights(len(inner.train_dates), half_life=h, floor=0.15)
        pl_t, _ = fit_predict_lgbm(xl_tr, yl_tr, xl_va, yl_va, xl_ev, sample_weight=wt_l, seed=seed)
        variants[f"f5_time_h{h}_lightgbm"] = ("lightgbm", pd.Series(pl_t, index=fold.eval_dates))

    # Best half-life weighted_mse for TQNet & PatchTST
    wt_seq = compute_exp_decay_weights(len(d_tr_seq), half_life=best_half_life, floor=0.15)
    for m_name, (ep, pat) in (("tqnet", (ep_tq, pat_tq)), ("patchtst", (ep_pt, pat_pt))):
        out_wt = fit_predict_sequence(
            m_name, x_tr_seq, p_tr_seq, y_tr_seq, x_va_seq, p_va_seq, y_va_seq, x_ev_seq, p_ev_seq,
            device=device, seed=seed, batch_size=batch_size, max_epochs=ep, patience=pat,
            loss_mode="weighted_mse", sample_weight_train=wt_seq,
        )
        variants[f"f5_time_best_{m_name}"] = (m_name, pd.Series(out_wt.eval_pred, index=fold.eval_dates))

    # Mahalanobis Regime-Similarity & Hybrid Time x Regime
    variants["f5_regime_ridge"] = (
        "ridge",
        run_periodic_tabular(
            "ridge", data.features, data.targets, data.usable_dates, t_cal, fold.eval_dates,
            step_days=21, regime_mode="regime", seed=seed,
        ),
    )
    variants["f5_regime_lightgbm"] = (
        "lightgbm",
        run_periodic_tabular(
            "lightgbm", data.features, data.targets, data.usable_dates, t_cal, fold.eval_dates,
            step_days=63, regime_mode="regime", seed=seed,
        ),
    )
    variants["f5_hybrid_time_regime_ridge"] = (
        "ridge",
        run_periodic_tabular(
            "ridge", data.features, data.targets, data.usable_dates, t_cal, fold.eval_dates,
            step_days=21, regime_mode="hybrid_time_regime", half_life=756.0, seed=seed,
        ),
    )
    variants["f5_hybrid_time_regime_lightgbm"] = (
        "lightgbm",
        run_periodic_tabular(
            "lightgbm", data.features, data.targets, data.usable_dates, t_cal, fold.eval_dates,
            step_days=63, regime_mode="hybrid_time_regime", half_life=756.0, seed=seed,
        ),
    )

    # ------------------------------------------------------------------
    # F6: Loss & Target Optimization (Dir 4)
    # ------------------------------------------------------------------
    variants["f6_huber_ridge"] = (
        "ridge",
        pd.Series(fit_predict_ridge(xr_tr_full, yr_tr_full, xr_ev, loss_mode="huber", seed=seed), index=fold.eval_dates),
    )
    pl_hub, _ = fit_predict_lgbm(xl_tr, yl_tr, xl_va, yl_va, xl_ev, objective="huber", seed=seed)
    variants["f6_huber_lightgbm"] = ("lightgbm", pd.Series(pl_hub, index=fold.eval_dates))

    variants["f6_mtl_pls_ridge"] = (
        "ridge",
        pd.Series(
            fit_predict_ridge(xr_tr_full, yr_tr_full, xr_ev, mtl_mode="pls_ridge", y_close_train=ycr_tr_full, seed=seed),
            index=fold.eval_dates,
        ),
    )
    variants["f6_mtl_aux_blend_ridge"] = (
        "ridge",
        pd.Series(
            fit_predict_ridge(xr_tr_full, yr_tr_full, xr_ev, mtl_mode="aux_blend", y_close_train=ycr_tr_full, seed=seed),
            index=fold.eval_dates,
        ),
    )

    for loss_tag in ("smooth_l1", "hybrid_ic", "soft_sharpe", "mtl"):
        for m_name, (ep, pat) in (("tqnet", (ep_tq, pat_tq)), ("patchtst", (ep_pt, pat_pt))):
            out_l = fit_predict_sequence(
                m_name, x_tr_seq, p_tr_seq, y_tr_seq, x_va_seq, p_va_seq, y_va_seq, x_ev_seq, p_ev_seq,
                device=device, seed=seed, batch_size=batch_size, max_epochs=ep, patience=pat,
                loss_mode=loss_tag,
                y_close_train=yc_tr_seq if loss_tag == "mtl" else None,
            )
            variants[f"f6_{loss_tag}_{m_name}"] = (m_name, pd.Series(out_l.eval_pred, index=fold.eval_dates))

    # ------------------------------------------------------------------
    # F9 (7B & 7C): Bagging, Label Winsorization & PatchTST Decomposition
    # ------------------------------------------------------------------
    variants["f9_7b_bag_ridge"] = (
        "ridge",
        pd.Series(
            fit_predict_ridge(xr_tr_full, yr_tr_full, xr_ev, bagging_members=10, subspace_cols=10, row_frac=0.80, seed=seed),
            index=fold.eval_dates,
        ),
    )
    pl_bag, _ = fit_predict_lgbm(
        xl_tr, yl_tr, xl_va, yl_va, xl_ev,
        bagging_seeds=[seed + k for k in range(5)], colsample_bytree=0.75, subsample=0.80,
    )
    variants["f9_7b_bag_lightgbm"] = ("lightgbm", pd.Series(pl_bag, index=fold.eval_dates))

    # TQNet & PatchTST M=3 bagging (reuse F2 seed 42 + seeds 43 & 44 with 13/16 subspace masking)
    n_seq_seeds = 1 if fast_smoke else 3
    for m_name, base_out, (ep, pat) in (
        ("tqnet", out_f2_tq, (ep_tq, pat_tq)),
        ("patchtst", out_f2_pt, (ep_pt, pat_pt)),
    ):
        acc = base_out.eval_pred.copy()
        for k in range(1, n_seq_seeds):
            rng_m = np.random.default_rng(seed + 100 * k + (0 if m_name == "tqnet" else 50))
            keep_idx = rng_m.choice(x_tr_seq.shape[-1], size=13, replace=False)
            col_mask = np.zeros(x_tr_seq.shape[-1], dtype=np.float32)
            col_mask[keep_idx] = 1.0
            out_m = fit_predict_sequence(
                m_name, x_tr_seq, p_tr_seq, y_tr_seq, x_va_seq, p_va_seq, y_va_seq, x_ev_seq, p_ev_seq,
                device=device, seed=seed + k, batch_size=batch_size, max_epochs=ep, patience=pat,
                feature_keep_mask=col_mask,
            )
            acc += out_m.eval_pred
        variants[f"f9_7b_bag_{m_name}"] = (m_name, pd.Series(acc / n_seq_seeds, index=fold.eval_dates))

    # 7C: Train-only [2%, 98%] label winsorization across all 4 models
    variants["f9_7c_winsor_ridge"] = (
        "ridge",
        pd.Series(fit_predict_ridge(xr_tr_full, yr_tr_full, xr_ev, label_winsor=True, seed=seed), index=fold.eval_dates),
    )
    pl_win, _ = fit_predict_lgbm(xl_tr, yl_tr, xl_va, yl_va, xl_ev, label_winsor=True, seed=seed)
    variants["f9_7c_winsor_lightgbm"] = ("lightgbm", pd.Series(pl_win, index=fold.eval_dates))
    for m_name, (ep, pat) in (("tqnet", (ep_tq, pat_tq)), ("patchtst", (ep_pt, pat_pt))):
        out_w = fit_predict_sequence(
            m_name, x_tr_seq, p_tr_seq, y_tr_seq, x_va_seq, p_va_seq, y_va_seq, x_ev_seq, p_ev_seq,
            device=device, seed=seed, batch_size=batch_size, max_epochs=ep, patience=pat,
            label_winsor=True,
        )
        variants[f"f9_7c_winsor_{m_name}"] = (m_name, pd.Series(out_w.eval_pred, index=fold.eval_dates))

    # 7C: PatchTST series_decomp(kernel_size=25)
    out_dec = fit_predict_sequence(
        "patchtst", x_tr_seq, p_tr_seq, y_tr_seq, x_va_seq, p_va_seq, y_va_seq, x_ev_seq, p_ev_seq,
        device=device, seed=seed, batch_size=batch_size, max_epochs=ep_pt, patience=pat_pt,
        decomposition=True, kernel_size=25,
    )
    variants["f9_7c_decomp_patchtst"] = ("patchtst", pd.Series(out_dec.eval_pred, index=fold.eval_dates))

    return variants


def _select_best_half_life_causally(
    data: PreparedData,
    pre_oof_y: pd.Series,
    seed: int,
) -> int:
    """Select best half-life h in {252, 504, 756, 1260} strictly on pre-2022 subfolds (no outer leakage)."""
    best_h, best_ic = 756, -np.inf
    for h in (252, 504, 756, 1260):
        oof_parts = []
        for sf in data.pre2022_subfolds:
            scaled_r, _ = fit_scaler_and_transform(
                data.features, RIDGE_FEATURES, sf.train_dates, max_transform_date=sf.eval_dates[-1]
            )
            wt = compute_exp_decay_weights(len(sf.train_dates), half_life=h, floor=0.15)
            p = fit_predict_ridge(
                scaled_r.loc[sf.train_dates].to_numpy(dtype=np.float64),
                data.targets.loc[sf.train_dates, "trade_ret"].to_numpy(dtype=np.float64),
                scaled_r.loc[sf.eval_dates].to_numpy(dtype=np.float64),
                sample_weight=wt,
                seed=seed,
            )
            oof_parts.append(pd.Series(p, index=sf.eval_dates))
        comb = pd.concat(oof_parts)
        ic = float(np.corrcoef(comb.to_numpy(), pre_oof_y.loc[comb.index].to_numpy())[0, 1])
        if np.isfinite(ic) and ic > best_ic:
            best_ic, best_h = ic, h
    return best_h


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ChiNext 399006 D-group ablation suite.")
    parser.add_argument("--device", choices=("cpu", "mps", "auto"), default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR_DEFAULT)
    parser.add_argument("--fast-smoke", action="store_true", help="2-epoch smoke mode for unit tests only.")
    args = parser.parse_args()

    t0 = perf_counter()
    device = resolve_torch_device(args.device, cpu_threads=4)
    print(f"[Init] device={device}, seed={args.seed}, fast_smoke={args.fast_smoke}", flush=True)

    data = prepare_all_data(ML_REPO_ROOT)
    strategy_cfg, frozen_record = load_frozen_strategy(ML_REPO_ROOT)
    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    preds_dir = out_dir / "preds"
    preds_dir.mkdir(parents=True, exist_ok=True)

    # 1. Pre-2022 inner OOF generation (2019, 2020, 2021) for causal Fold 2022 OOF pool
    print("[Stage 1/6] Generating pre-2022 causal inner OOF (2019-2021)...", flush=True)
    pre_oof_list: list[pd.DataFrame] = []
    for sf in data.pre2022_subfolds:
        sf_preds = _fit_single_fold_baselines(
            sf, data, device=device, batch_size=args.batch_size, seed=args.seed, fast_smoke=args.fast_smoke
        )
        pre_oof_list.append(pd.DataFrame(sf_preds))
    pre_oof_df = pd.concat(pre_oof_list, axis=0)
    pre_oof_y = data.targets.loc[pre_oof_df.index, "trade_ret"]
    best_h = _select_best_half_life_causally(data, pre_oof_y, seed=args.seed)
    print(f"  Pre-2022 OOF rows={len(pre_oof_df)}, causal best half-life h={best_h}", flush=True)

    # 2. Run 4 Outer Folds (2022..2025): F2-F6, F9(7B/7C), plus F7 & F9(7A/7D) using expanding causal OOF
    print("[Stage 2/6] Running 4-fold walk-forward ablations (F2-F7, F9)...", flush=True)
    oof_pool_df = pre_oof_df.copy()
    fold_rows: list[dict[str, Any]] = []
    # Keep daily net returns for DSR & CSCV PBO: {variant_name: list of per-fold daily_return Series}
    frozen_daily_returns: dict[str, list[pd.Series]] = {}
    all_fold_preds: dict[str, dict[str, pd.Series]] = {}  # fold.name -> {variant: Series}
    variant_families: dict[str, str] = {}
    ensemble_weights_log: dict[str, Any] = {}

    for fold in data.outer_folds:
        ft0 = perf_counter()
        print(f"  -> Fold {fold.name} (train={len(fold.train_dates)}, eval={len(fold.eval_dates)})...", flush=True)
        single_vars = _run_all_fold_variants(
            fold, data, device=device, batch_size=args.batch_size,
            seed=args.seed, fast_smoke=args.fast_smoke, best_half_life=best_h,
        )

        # Build F7 Ensembles using strictly causal expanding OOF pool O_f
        eval_f2_df = pd.DataFrame({fam: single_vars[f"f2_{fam}"][1] for fam in FAMILIES})
        y_oof_pool = data.targets.loc[oof_pool_df.index, "trade_ret"]
        y_eval_true = data.targets.loc[fold.eval_dates, "trade_ret"]

        ensembles, w_meta = build_all_ensembles(
            oof_preds=oof_pool_df[list(FAMILIES)],
            y_oof=y_oof_pool,
            eval_preds=eval_f2_df,
            y_eval_true=y_eval_true,
            return_end_dates=data.targets["return_end_date"],
        )
        ensemble_weights_log[fold.name] = w_meta

        # F9 7A: Causal Signal Distribution Calibration (all 4 F2 models + ens_equal & ens_simplex_ridge)
        mu_y_o = float(y_oof_pool.mean())
        sd_y_o = max(float(y_oof_pool.std(ddof=0)), 1e-8)
        aligned_oof_cols = {}
        for fam in FAMILIES:
            mk = float(oof_pool_df[fam].mean())
            sk = max(float(oof_pool_df[fam].std(ddof=0)), 1e-8)
            aligned_oof_cols[fam] = (oof_pool_df[fam] - mk) / sk * sd_y_o + mu_y_o
        aligned_oof_df = pd.DataFrame(aligned_oof_cols, index=oof_pool_df.index)

        for fam in FAMILIES:
            single_vars[f"f9_7a_cal_{fam}"] = (
                fam,
                causal_signal_calibration(oof_pool_df[fam], y_oof_pool, single_vars[f"f2_{fam}"][1]),
            )
        oof_eq_pred = aligned_oof_df.mean(axis=1)
        single_vars["f9_7a_cal_ens_equal"] = (
            "ensemble",
            causal_signal_calibration(oof_eq_pred, y_oof_pool, ensembles["ens_equal"]),
        )
        w_sr = np.asarray(w_meta["simplex_ridge"], dtype=np.float64)
        oof_sr_pred = pd.Series(aligned_oof_df.to_numpy(dtype=np.float64) @ w_sr, index=oof_pool_df.index)
        single_vars["f9_7a_cal_ens_simplex_ridge"] = (
            "ensemble",
            causal_signal_calibration(oof_sr_pred, y_oof_pool, ensembles["ens_simplex_ridge"]),
        )

        # F9 7D: Disagreement Shrinkage & OOF Meta-Labeling
        single_vars["f9_7d_disagreement_shrink"] = (
            "ensemble",
            disagreement_uncertainty_shrinkage(oof_pool_df[list(FAMILIES)], y_oof_pool, eval_f2_df),
        )
        single_vars["f9_7d_meta_labeling"] = (
            "ensemble",
            meta_labeling_filter(data.features, oof_pool_df[list(FAMILIES)], y_oof_pool, eval_f2_df),
        )

        for e_name, e_ser in ensembles.items():
            single_vars[e_name] = ("ensemble", e_ser)

        # Record & evaluate benchmarks + all variants under sign & frozen
        bm_res = evaluate_benchmarks_on_window(data.prices, fold.backtest_start, fold.backtest_end)
        bh_ret = bm_res["buy_hold"][0]["total_return"]
        for bm_name, (bm_metrics, _) in bm_res.items():
            fold_rows.append(
                {
                    "fold": fold.name,
                    "variant": f"benchmark_{bm_name}",
                    "family": "benchmark",
                    "strategy": bm_name,
                    **bm_metrics,
                    "excess_vs_buy_hold": bm_metrics["total_return"] - bh_ret,
                }
            )

        all_fold_preds[fold.name] = {}
        for v_name, (fam, pred_ser) in single_vars.items():
            variant_families[v_name] = fam
            all_fold_preds[fold.name][v_name] = pred_ser
            eval_out = evaluate_prediction_on_window(
                prices=data.prices,
                prediction=pred_ser,
                y_true=y_eval_true,
                start=fold.backtest_start,
                end=fold.backtest_end,
                strategy_config=strategy_cfg,
            )
            for strat_name, (m_dict, daily_df) in eval_out.items():
                fold_rows.append(
                    {
                        "fold": fold.name,
                        "variant": v_name,
                        "family": fam,
                        "strategy": strat_name,
                        **m_dict,
                        "excess_vs_buy_hold": m_dict["total_return"] - bh_ret,
                    }
                )
                if strat_name == "frozen":
                    frozen_daily_returns.setdefault(v_name, []).append(daily_df["daily_return"].iloc[1:])

        # Export compatible prediction CSVs for key models on this fold
        fold_pred_dir = preds_dir / f"fold_{fold.name}"
        for export_key in (
            "f2_ridge", "f2_lightgbm", "f2_tqnet", "f2_patchtst",
            "ens_equal", "ens_simplex_ridge", "ens_rank_avg", "ens_online_hedge",
        ):
            export_compatible_prediction_csv(
                fold_pred_dir / f"{export_key}.csv",
                single_vars[export_key][1],
                data.targets,
            )

        # Expand causal OOF pool with current fold's F2 OOS predictions for next fold
        oof_pool_df = pd.concat([oof_pool_df, eval_f2_df], axis=0)
        print(f"     Fold {fold.name} done in {perf_counter() - ft0:.1f}s", flush=True)

    # 3. Export fold_comparison.csv & fold_summary.csv with Member D Retention Gate
    print("[Stage 3/6] Computing fold summaries & Member D retention gate...", flush=True)
    fold_comp_df = pd.DataFrame(fold_rows)
    fold_comp_df.to_csv(out_dir / "fold_comparison.csv", index=False, encoding="utf-8-sig")

    # Build fold_summary.csv for frozen & sign
    frozen_only = fold_comp_df[fold_comp_df["strategy"] == "frozen"].copy()
    f2_by_fam: dict[str, pd.DataFrame] = {
        fam: frozen_only[frozen_only["variant"] == f"f2_{fam}"].set_index("fold")
        for fam in FAMILIES
    }
    f2_mean_by_fold = (
        frozen_only[frozen_only["variant"].isin([f"f2_{f}" for f in FAMILIES])]
        .groupby("fold")[["total_return", "max_drawdown"]]
        .mean()
    )
    f2_best_fam = max(FAMILIES, key=lambda f: float(f2_by_fam[f]["total_return"].mean()))
    f2_best_df = f2_by_fam[f2_best_fam]

    summary_rows: list[dict[str, Any]] = []
    for (v_name, strat_name), grp in fold_comp_df.groupby(["variant", "strategy"], sort=False):
        fam = grp["family"].iloc[0]
        row: dict[str, Any] = {
            "variant": v_name,
            "family": fam,
            "strategy": strat_name,
            "mean_total_return": float(grp["total_return"].mean()),
            "mean_annual_return": float(grp["annual_return"].mean()),
            "mean_sharpe_rf0": float(grp["sharpe_rf0"].mean()),
            "mean_max_drawdown": float(grp["max_drawdown"].mean()),
            "worst_fold_mdd": float(grp["max_drawdown"].max()),
            "mean_excess_vs_bh": float(grp["excess_vs_buy_hold"].mean()),
            "mean_rmse_trade": float(grp["rmse_trade"].mean()) if grp["rmse_trade"].notna().all() else np.nan,
            "mean_direction_accuracy": (
                float(grp["direction_accuracy"].mean()) if grp["direction_accuracy"].notna().all() else np.nan
            ),
            "mean_pearson_ic": float(grp["pearson_ic"].mean()) if grp["pearson_ic"].notna().all() else np.nan,
            "mean_turnover": float(grp["cumulative_turnover"].mean()),
            "total_fees_sum": float(grp["total_fees"].sum()),
        }
        for _, f_row in grp.iterrows():
            row[f"ret_{f_row['fold']}"] = float(f_row["total_return"])
            row[f"mdd_{f_row['fold']}"] = float(f_row["max_drawdown"])

        # Member D Retention Gate (evaluated on frozen policy against family F2 baseline or F2-mean/F2-best)
        if strat_name == "frozen" and fam != "benchmark":
            g_idx = grp.set_index("fold")
            ref_df = f2_mean_by_fold if fam == "ensemble" else f2_by_fam[fam]
            beat_cnt = int((g_idx["total_return"] > ref_df["total_return"]).sum())
            worst_mdd_delta = float(g_idx["max_drawdown"].max() - ref_df["max_drawdown"].max())
            gate_pass = bool(beat_cnt >= 3 and worst_mdd_delta <= 0.02)
            row["gate_ref"] = "f2_mean" if fam == "ensemble" else f"f2_{fam}"
            row["gate_beat_folds"] = beat_cnt
            row["gate_worst_mdd_delta"] = worst_mdd_delta
            row["gate_pass"] = gate_pass

            if fam == "ensemble":
                beat_best = int((g_idx["total_return"] > f2_best_df["total_return"]).sum())
                mdd_delta_best = float(g_idx["max_drawdown"].max() - f2_best_df["max_drawdown"].max())
                row["gate_vs_best_single_ref"] = f"f2_{f2_best_fam}"
                row["gate_vs_best_single_beats"] = beat_best
                row["gate_vs_best_single_mdd_delta"] = mdd_delta_best
                row["gate_vs_best_single_pass"] = bool(beat_best >= 3 and mdd_delta_best <= 0.02)
        summary_rows.append(row)

    fold_summary_df = pd.DataFrame(summary_rows)
    fold_summary_df.to_csv(out_dir / "fold_summary.csv", index=False, encoding="utf-8-sig")

    # 4. F8 Diagnostics: DSR & CSCV PBO across all frozen variants
    print("[Stage 4/6] Computing Deflated Sharpe Ratio & CSCV PBO (S=12, 924 splits)...", flush=True)
    returns_mat = pd.DataFrame(
        {v: pd.concat(series_list, axis=0) for v, series_list in frozen_daily_returns.items()}
    )
    dsr_info = compute_deflated_sharpe_ratios(returns_mat)
    pbo_info = compute_cscv_pbo(returns_mat, n_blocks=12)
    dsr_pbo_payload = {
        "deflated_sharpe": dsr_info,
        "cscv_pbo": pbo_info,
        "ensemble_weights_by_fold": ensemble_weights_log,
    }
    (out_dir / "dsr_pbo_diagnostics.json").write_text(
        json.dumps(dsr_pbo_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    # 5. F9 Single-Rule Frozen Strategy Diagnostic Ablations (In-Memory)
    print("[Stage 5/6] Running F9 single-rule frozen strategy ablations...", flush=True)
    risk_ablation_rows: list[dict[str, Any]] = []
    ablation_models = (
        "f2_ridge", "f2_lightgbm", "f2_tqnet", "f2_patchtst",
        "ens_equal", "ens_simplex_ridge", "ens_online_hedge",
    )
    risk_cfgs = get_risk_ablation_configs(strategy_cfg)
    for fold in data.outer_folds:
        for m_key in ablation_models:
            pred_ser = all_fold_preds[fold.name][m_key]
            for cfg_name, cfg_obj in risk_cfgs.items():
                from backtest_baselines import Fees
                from src.strategy import CostAwareStrategy

                met, _, _ = evaluate_single_backtest(
                    prices=data.prices,
                    predictions=pred_ser,
                    start=fold.backtest_start,
                    end=fold.backtest_end,
                    policy=CostAwareStrategy(cfg_obj, Fees()),
                )
                risk_ablation_rows.append(
                    {
                        "fold": fold.name,
                        "model": m_key,
                        "ablation_rule": cfg_name,
                        **met,
                    }
                )
    pd.DataFrame(risk_ablation_rows).to_csv(out_dir / "risk_ablation.csv", index=False, encoding="utf-8-sig")

    # 6. Validation Reference Slice (2024-10-11 .. 2025-10-10) strictly trained <= 2024-10-08
    print("[Stage 6/6] Running validation reference slice (2024-10-11..2025-10-10)...", flush=True)
    val_spec = data.val_2024_2025
    val_vars = _run_all_fold_variants(
        val_spec, data, device=device, batch_size=args.batch_size,
        seed=args.seed, fast_smoke=args.fast_smoke, best_half_life=best_h,
    )
    # Causal OOF strictly < 2024-10-11: pre2022 + 2022 + 2023 + 2024[return_end_date < 2024-10-11]
    fold24_f2 = pd.DataFrame({fam: all_fold_preds["2024"][f"f2_{fam}"] for fam in FAMILIES})
    fold24_keep = data.targets.loc[fold24_f2.index, "return_end_date"] < pd.Timestamp("2024-10-11")
    oof_val_df = pd.concat(
        [
            pre_oof_df,
            pd.DataFrame({fam: all_fold_preds["2022"][f"f2_{fam}"] for fam in FAMILIES}),
            pd.DataFrame({fam: all_fold_preds["2023"][f"f2_{fam}"] for fam in FAMILIES}),
            fold24_f2.loc[fold24_keep],
        ],
        axis=0,
    )
    assert_max_date_cutoff(
        data.targets.loc[oof_val_df.index, "return_end_date"],
        cutoff=pd.Timestamp("2024-10-10"),
        label="val_slice_oof",
    )
    y_oof_val = data.targets.loc[oof_val_df.index, "trade_ret"]
    y_val_true = data.targets.loc[val_spec.eval_dates, "trade_ret"]
    val_f2_eval_df = pd.DataFrame({fam: val_vars[f"f2_{fam}"][1] for fam in FAMILIES})

    val_ensembles, val_w_meta = build_all_ensembles(
        oof_preds=oof_val_df[list(FAMILIES)],
        y_oof=y_oof_val,
        eval_preds=val_f2_eval_df,
        y_eval_true=y_val_true,
        return_end_dates=data.targets["return_end_date"],
    )
    for e_name, e_ser in val_ensembles.items():
        val_vars[e_name] = ("ensemble", e_ser)

    mu_y_v = float(y_oof_val.mean())
    sd_y_v = max(float(y_oof_val.std(ddof=0)), 1e-8)
    aligned_oof_val_cols = {}
    for fam in FAMILIES:
        mk = float(oof_val_df[fam].mean())
        sk = max(float(oof_val_df[fam].std(ddof=0)), 1e-8)
        aligned_oof_val_cols[fam] = (oof_val_df[fam] - mk) / sk * sd_y_v + mu_y_v
    aligned_oof_val_df = pd.DataFrame(aligned_oof_val_cols, index=oof_val_df.index)

    for fam in FAMILIES:
        val_vars[f"f9_7a_cal_{fam}"] = (
            fam,
            causal_signal_calibration(oof_val_df[fam], y_oof_val, val_vars[f"f2_{fam}"][1]),
        )
    val_oof_eq_pred = aligned_oof_val_df.mean(axis=1)
    val_vars["f9_7a_cal_ens_equal"] = (
        "ensemble",
        causal_signal_calibration(val_oof_eq_pred, y_oof_val, val_ensembles["ens_equal"]),
    )
    val_w_sr = np.asarray(val_w_meta["simplex_ridge"], dtype=np.float64)
    val_oof_sr_pred = pd.Series(aligned_oof_val_df.to_numpy(dtype=np.float64) @ val_w_sr, index=oof_val_df.index)
    val_vars["f9_7a_cal_ens_simplex_ridge"] = (
        "ensemble",
        causal_signal_calibration(val_oof_sr_pred, y_oof_val, val_ensembles["ens_simplex_ridge"]),
    )
    val_vars["f9_7d_disagreement_shrink"] = (
        "ensemble",
        disagreement_uncertainty_shrinkage(oof_val_df[list(FAMILIES)], y_oof_val, val_f2_eval_df),
    )
    val_vars["f9_7d_meta_labeling"] = (
        "ensemble",
        meta_labeling_filter(data.features, oof_val_df[list(FAMILIES)], y_oof_val, val_f2_eval_df),
    )

    val_rows: list[dict[str, Any]] = []
    bm_val = evaluate_benchmarks_on_window(data.prices, val_spec.backtest_start, val_spec.backtest_end)
    bh_val_ret = bm_val["buy_hold"][0]["total_return"]
    for bm_name, (bm_m, _) in bm_val.items():
        val_rows.append(
            {
                "variant": f"benchmark_{bm_name}",
                "family": "benchmark",
                "strategy": bm_name,
                **bm_m,
                "excess_vs_buy_hold": bm_m["total_return"] - bh_val_ret,
            }
        )
    for v_name, (fam, pred_ser) in val_vars.items():
        eval_out = evaluate_prediction_on_window(
            prices=data.prices,
            prediction=pred_ser,
            y_true=y_val_true,
            start=val_spec.backtest_start,
            end=val_spec.backtest_end,
            strategy_config=strategy_cfg,
        )
        for strat_name, (m_dict, _) in eval_out.items():
            val_rows.append(
                {
                    "variant": v_name,
                    "family": fam,
                    "strategy": strat_name,
                    **m_dict,
                    "excess_vs_buy_hold": m_dict["total_return"] - bh_val_ret,
                }
            )
    pd.DataFrame(val_rows).to_csv(out_dir / "val_2024_2025_comparison.csv", index=False, encoding="utf-8-sig")

    val_pred_dir = preds_dir / "val_2024_2025"
    for export_key in (
        "f2_ridge", "f2_lightgbm", "f2_tqnet", "f2_patchtst",
        "ens_equal", "ens_simplex_ridge", "ens_rank_avg", "ens_online_hedge",
    ):
        export_compatible_prediction_csv(
            val_pred_dir / f"{export_key}.csv",
            val_vars[export_key][1],
            data.targets,
        )

    runtime_sec = perf_counter() - t0
    manifest = {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "seed": args.seed,
        "device": str(device),
        "fast_smoke": bool(args.fast_smoke),
        "runtime_sec": round(runtime_sec, 3),
        "max_price_date": data.prices.index.max().strftime("%Y-%m-%d"),
        "hard_cutoff_date": HARD_CUTOFF_STR,
        "cutoff_verified": bool(data.prices.index.max().strftime("%Y-%m-%d") <= HARD_CUTOFF_STR),
        "n_trials_frozen": dsr_info["n_trials"],
        "causal_best_half_life": best_h,
        "frozen_inputs_sha256": data.verified_hashes,
        "frozen_strategy_config": frozen_record["config"],
        "package_versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "lightgbm": lightgbm.__version__,
            "torch": torch.__version__,
            "scipy": scipy.__version__,
        },
    }
    (out_dir / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"[Done] All experiments finished in {runtime_sec:.1f}s. Results saved to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
