"""Periodic/rolling retraining (F4), time & regime weighting (F5), multi-model ensembling (F7), and causal calibration / uncertainty filtering (F9 7A/7D)."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy.optimize import minimize, nnls
from scipy.stats import norm
from sklearn.covariance import LedoitWolf
from sklearn.linear_model import LogisticRegression
import torch

from d_group_experiments.anti_leakage import assert_max_date_cutoff, assert_purged_split
from d_group_experiments.data_pipeline import (
    LIGHTGBM_FEATURES,
    REGIME_FEATURES,
    RIDGE_FEATURES,
    build_seq64,
    fit_scaler_and_transform,
    make_purged_inner_split,
)
from d_group_experiments.models_core import (
    fit_predict_lgbm,
    fit_predict_ridge,
    fit_predict_sequence,
)


# ---------------------------------------------------------------------------
# F5: Exponential Time Decay & Mahalanobis Regime Weighting
# ---------------------------------------------------------------------------

def compute_exp_decay_weights(n_train: int, half_life: float, floor: float = 0.15) -> np.ndarray:
    """Compute floor-bounded, mean-1 normalized exponential recency weights."""
    if n_train <= 0:
        raise ValueError("n_train must be positive.")
    lags = np.arange(n_train - 1, -1, -1, dtype=np.float64)
    raw = np.maximum(floor, np.power(2.0, -lags / float(half_life)))
    return raw / float(raw.mean())


def compute_mahalanobis_regime_weights(
    features: pd.DataFrame,
    train_dates: pd.DatetimeIndex,
    anchor_date: pd.Timestamp,
    t_refit: pd.Timestamp,
    floor: float = 0.15,
) -> np.ndarray:
    """Compute causal Mahalanobis regime-similarity weights (Czasonis et al. 2022) via LedoitWolf."""
    if anchor_date >= t_refit:
        raise AssertionError(f"anchor_date {anchor_date} must be strictly < t_refit {t_refit}")
    cols = list(REGIME_FEATURES)
    z_train_raw = features.loc[train_dates, cols].astype(float)
    lower = z_train_raw.quantile(0.01)
    upper = z_train_raw.quantile(0.99)
    z_clipped = z_train_raw.clip(lower=lower, upper=upper, axis=1)
    mu = z_clipped.mean()
    std = z_clipped.std(ddof=0).replace(0.0, 1.0)
    z_std = ((z_clipped - mu) / std).to_numpy(dtype=np.float64)

    z_anchor_raw = features.loc[[anchor_date], cols].astype(float).clip(lower=lower, upper=upper, axis=1)
    z_star = ((z_anchor_raw - mu) / std).to_numpy(dtype=np.float64)[0]

    lw = LedoitWolf().fit(z_std)
    cov = lw.covariance_ + 1e-4 * np.eye(len(cols), dtype=np.float64)
    inv_cov = np.linalg.inv(cov)

    diff = z_std - z_star[None, :]
    d2 = np.einsum("ij,jk,ik->i", diff, inv_cov, diff)
    tau = max(float(np.median(d2)), 1e-4)
    raw = np.maximum(floor, np.exp(-d2 / (2.0 * tau)))
    return raw / float(raw.mean())


# ---------------------------------------------------------------------------
# F4 & F5: Periodic / Rolling / Regime Refit Drivers
# ---------------------------------------------------------------------------

def _eligible_train_dates_before(
    usable_dates: pd.DatetimeIndex,
    return_end_dates: pd.Series,
    t_refit: pd.Timestamp,
    rolling_window: int | None = None,
) -> pd.DatetimeIndex:
    eligible_mask = (usable_dates < t_refit) & (return_end_dates.loc[usable_dates].to_numpy() < np.datetime64(t_refit))
    eligible = usable_dates[eligible_mask]
    if rolling_window is not None and len(eligible) > rolling_window:
        eligible = eligible[-rolling_window:]
    return eligible


def run_periodic_tabular(
    model_name: str,
    features: pd.DataFrame,
    targets: pd.DataFrame,
    usable_dates: pd.DatetimeIndex,
    trading_calendar: pd.DatetimeIndex,
    eval_dates: pd.DatetimeIndex,
    *,
    step_days: int,
    rolling_window: int | None = None,
    regime_mode: str | None = None,  # None, "regime", "hybrid_time_regime"
    half_life: float = 756.0,
    seed: int = 42,
) -> pd.Series:
    """Run causal periodic or rolling refits for Ridge or LightGBM."""
    assert_max_date_cutoff(eval_dates, label=f"periodic_{model_name}")
    cols = list(RIDGE_FEATURES if model_name == "ridge" else LIGHTGBM_FEATURES)
    preds = pd.Series(index=eval_dates, dtype=np.float64)

    for start_idx in range(0, len(eval_dates), step_days):
        block_dates = eval_dates[start_idx : start_idx + step_days]
        t_refit = block_dates[0]
        train_dates = _eligible_train_dates_before(
            usable_dates, targets["return_end_date"], t_refit, rolling_window=rolling_window
        )
        assert_purged_split(
            train_dates=train_dates,
            train_return_end_dates=targets["return_end_date"],
            eval_first_date=t_refit,
            min_purge_days=2,
            embargo_days=0,
            trading_calendar=trading_calendar,
            label=f"periodic_{model_name}_{t_refit.strftime('%Y%m%d')}",
        )

        # Sample weighting (for regime / hybrid)
        if regime_mode in ("regime", "hybrid_time_regime"):
            refit_pos = int(trading_calendar.get_loc(t_refit))
            anchor_date = trading_calendar[refit_pos - 1]
            w_reg = compute_mahalanobis_regime_weights(features, train_dates, anchor_date, t_refit, floor=0.15)
            if regime_mode == "hybrid_time_regime":
                w_time = compute_exp_decay_weights(len(train_dates), half_life=half_life, floor=0.15)
                u_hyb = np.maximum(0.15, w_time * w_reg)
                sw_full = u_hyb / float(u_hyb.mean())
            else:
                sw_full = w_reg
        else:
            sw_full = None

        if model_name == "ridge":
            scaled, _ = fit_scaler_and_transform(features, cols, train_dates, max_transform_date=block_dates[-1])
            x_tr = scaled.loc[train_dates].to_numpy(dtype=np.float64)
            y_tr = targets.loc[train_dates, "trade_ret"].to_numpy(dtype=np.float64)
            x_ev = scaled.loc[block_dates].to_numpy(dtype=np.float64)
            block_pred = fit_predict_ridge(x_tr, y_tr, x_ev, sample_weight=sw_full, seed=seed)
        else:
            inner = make_purged_inner_split(
                train_dates, targets["return_end_date"], trading_calendar, val_len=252, embargo_days=5
            )
            scaled, _ = fit_scaler_and_transform(
                features, cols, inner.train_dates, max_transform_date=block_dates[-1]
            )
            x_tr = scaled.loc[inner.train_dates].to_numpy(dtype=np.float64)
            y_tr = targets.loc[inner.train_dates, "trade_ret"].to_numpy(dtype=np.float64)
            x_va = scaled.loc[inner.val_dates].to_numpy(dtype=np.float64)
            y_va = targets.loc[inner.val_dates, "trade_ret"].to_numpy(dtype=np.float64)
            x_ev = scaled.loc[block_dates].to_numpy(dtype=np.float64)
            if sw_full is not None:
                # Map inner_train subset weights cleanly and re-normalize to mean 1
                pos_map = train_dates.get_indexer(inner.train_dates)
                sw_inner = sw_full[pos_map]
                sw_inner = sw_inner / float(sw_inner.mean())
            else:
                sw_inner = None
            block_pred, _ = fit_predict_lgbm(
                x_tr, y_tr, x_va, y_va, x_ev, sample_weight=sw_inner, seed=seed
            )

        preds.loc[block_dates] = block_pred

    return preds


def run_periodic_sequence(
    model_name: str,
    features: pd.DataFrame,
    targets: pd.DataFrame,
    usable_dates: pd.DatetimeIndex,
    trading_calendar: pd.DatetimeIndex,
    eval_dates: pd.DatetimeIndex,
    *,
    step_days: int,
    warm_start: bool = True,
    device: torch.device,
    batch_size: int = 128,
    seed: int = 42,
    fast_smoke: bool = False,
) -> pd.Series:
    """Run semi-annual (126d) or quarterly (63d) expanding refits with optional warm-starting for TQNet / PatchTST."""
    assert_max_date_cutoff(eval_dates, label=f"periodic_seq_{model_name}")
    cols = list(LIGHTGBM_FEATURES)
    preds = pd.Series(index=eval_dates, dtype=np.float64)
    prev_state: dict[str, torch.Tensor] | None = None

    for block_idx, start_idx in enumerate(range(0, len(eval_dates), step_days)):
        block_dates = eval_dates[start_idx : start_idx + step_days]
        t_refit = block_dates[0]
        train_dates = _eligible_train_dates_before(usable_dates, targets["return_end_date"], t_refit)
        inner = make_purged_inner_split(
            train_dates, targets["return_end_date"], trading_calendar, val_len=252, embargo_days=5
        )
        scaled, _ = fit_scaler_and_transform(
            features, cols, inner.train_dates, max_transform_date=block_dates[-1]
        )
        x_tr, p_tr, d_tr = build_seq64(scaled, inner.train_dates, lookback=64)
        x_va, p_va, d_va = build_seq64(scaled, inner.val_dates, lookback=64)
        x_ev, p_ev, d_ev = build_seq64(scaled, block_dates, lookback=64)
        if not d_ev.equals(block_dates):
            raise AssertionError("Eval block dates lost rows in seq64.")

        y_tr = targets.loc[d_tr, "trade_ret"].to_numpy(dtype=np.float64)
        y_va = targets.loc[d_va, "trade_ret"].to_numpy(dtype=np.float64)

        if fast_smoke:
            max_ep, pat, lr_sc = 2, 2, (0.3 if (warm_start and block_idx >= 1) else 1.0)
        elif block_idx == 0 or not warm_start:
            max_ep = 20 if model_name == "tqnet" else 15
            pat = 4
            lr_sc = 1.0
        else:
            if step_days >= 126:
                max_ep, pat = 6, 3
            else:
                max_ep, pat = 5, 2
            lr_sc = 0.3

        out = fit_predict_sequence(
            model_name,
            x_tr,
            p_tr,
            y_tr,
            x_va,
            p_va,
            y_va,
            x_ev,
            p_ev,
            device=device,
            seed=seed + block_idx,
            batch_size=batch_size,
            max_epochs=max_ep,
            patience=pat,
            lr_scale=lr_sc,
            init_state_dict=prev_state if (warm_start and block_idx >= 1) else None,
        )
        prev_state = out.best_state_dict
        preds.loc[block_dates] = out.eval_pred

    return preds


# ---------------------------------------------------------------------------
# F7: Multi-Model Ensembling (Causal OOF Alignment, Stacking, Rank, Hedge, Exp3.S)
# ---------------------------------------------------------------------------

def _align_predictions(
    oof_preds: pd.DataFrame,
    y_oof: pd.Series,
    eval_preds: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, float, float]:
    """Scale-align each model's predictions onto y_oof's mean/std strictly using OOF stats."""
    mu_y = float(y_oof.mean())
    std_y = max(float(y_oof.std(ddof=0)), 1e-8)

    aligned_oof = pd.DataFrame(index=oof_preds.index, columns=oof_preds.columns, dtype=np.float64)
    aligned_eval = pd.DataFrame(index=eval_preds.index, columns=eval_preds.columns, dtype=np.float64)
    for col in oof_preds.columns:
        mu_k = float(oof_preds[col].mean())
        std_k = max(float(oof_preds[col].std(ddof=0)), 1e-8)
        aligned_oof[col] = (oof_preds[col] - mu_k) / std_k * std_y + mu_y
        aligned_eval[col] = (eval_preds[col] - mu_k) / std_k * std_y + mu_y
    return aligned_oof, aligned_eval, mu_y, std_y


def _solve_simplex_ridge(Y: np.ndarray, y: np.ndarray, l2_reg: float = 1e-2) -> np.ndarray:
    k = Y.shape[1]
    w0 = np.full(k, 1.0 / k, dtype=np.float64)
    n = len(y)
    if n == 0:
        return w0
    inv_var = 1.0 / max(float(np.var(y)), 1e-12)

    def obj(w: np.ndarray) -> float:
        resid = Y @ w - y
        return float(inv_var * np.mean(resid ** 2) + l2_reg * np.sum((w - w0) ** 2))

    def jac(w: np.ndarray) -> np.ndarray:
        resid = Y @ w - y
        return inv_var * (2.0 / n) * (Y.T @ resid) + 2.0 * l2_reg * (w - w0)

    res = minimize(
        obj,
        w0,
        jac=jac,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * k,
        constraints=[
            {
                "type": "eq",
                "fun": lambda w: float(np.sum(w) - 1.0),
                "jac": lambda _w: np.ones(k, dtype=np.float64),
            }
        ],
        options={"ftol": 1e-12, "maxiter": 500},
    )
    if not res.success or not np.isfinite(res.x).all():
        return w0
    w = np.clip(res.x, 0.0, 1.0)
    s = float(w.sum())
    return w / s if s > 1e-12 else w0


def _causal_rank_average(
    oof_preds: pd.DataFrame,
    y_oof: pd.Series,
    eval_preds: pd.DataFrame,
    window: int = 252,
) -> pd.Series:
    """Compute causal trailing percentile rank average mapped via Gaussian PPF to OOF scale."""
    mu_y = float(y_oof.mean())
    std_y = max(float(y_oof.std(ddof=0)), 1e-8)
    combined = pd.concat([oof_preds, eval_preds], axis=0)
    n_oof = len(oof_preds)
    n_eval = len(eval_preds)
    models = list(oof_preds.columns)
    k = len(models)

    out = np.zeros(n_eval, dtype=np.float64)
    for t in range(n_eval):
        end_idx = n_oof + t
        start_idx = max(0, end_idx + 1 - window)
        hist = combined.iloc[start_idx : end_idx + 1]  # strictly <= t
        u_sum = 0.0
        for m in models:
            col_vals = hist[m].to_numpy(dtype=np.float64)
            cur = col_vals[-1]
            # Average tie-safe rank strictly inside trailing window [start_idx .. end_idx]
            rank_pos = float(np.sum(col_vals < cur) + 0.5 * np.sum(col_vals == cur) + 0.5)
            u_sum += rank_pos / (len(col_vals) + 1.0)
        u_bar = float(np.clip(u_sum / k, 0.005, 0.995))
        out[t] = mu_y + std_y * float(norm.ppf(u_bar))
    return pd.Series(out, index=eval_preds.index, dtype=np.float64)


def _online_hedge_and_exp3s(
    aligned_oof: pd.DataFrame,
    y_oof: pd.Series,
    aligned_eval: pd.DataFrame,
    y_eval_true: pd.Series,
    return_end_dates: pd.Series,
) -> tuple[pd.Series, pd.Series]:
    """Causal online Discounted Hedge & Exp3.S enforcing strict 2-day realization lag (s <= t - 2)."""
    var_y = max(float(y_oof.var(ddof=0)), 1e-8)
    models = list(aligned_eval.columns)
    k = len(models)
    eval_dates = aligned_eval.index
    n_eval = len(eval_dates)
    Y_eval = aligned_eval.to_numpy(dtype=np.float64)
    y_true_arr = y_eval_true.loc[eval_dates].to_numpy(dtype=np.float64)
    ret_ends = pd.to_datetime(return_end_dates.loc[eval_dates]).to_numpy()

    # Discounted Hedge params
    gamma_disc, eta_hedge, alpha_mix = 0.99, 0.10, 0.05
    W_hedge = np.full(k, 1.0 / k, dtype=np.float64)

    # Exp3.S params
    gamma_exp3, eta_exp3, alpha_share = 0.10, 0.08, 0.02
    W_exp3 = np.full(k, 1.0 / k, dtype=np.float64)

    hedge_out = np.zeros(n_eval, dtype=np.float64)
    exp3_out = np.zeros(n_eval, dtype=np.float64)

    next_unobserved = 0
    for t in range(n_eval):
        cur_date = np.datetime64(eval_dates[t])
        # Reveal ONLY signals s whose trade_ret has already resolved on or before cur_date (s <= t - 2)
        while next_unobserved < t and ret_ends[next_unobserved] <= cur_date:
            s = next_unobserved
            if s > t - 2:
                raise AssertionError(
                    f"Causal lag violation in online ensemble: s={s}, t={t}, "
                    f"ret_end={ret_ends[s]}, cur={cur_date}"
                )
            loss_s = np.clip(((Y_eval[s] - y_true_arr[s]) ** 2) / var_y, 0.0, 10.0)

            # Discounted Hedge update
            W_hedge = (W_hedge ** gamma_disc) * np.exp(-eta_hedge * loss_s)
            W_hedge = np.maximum(W_hedge, 1e-12)
            W_hedge /= float(W_hedge.sum())

            # Exp3.S update (deterministic expected allocation)
            p_s = (1.0 - gamma_exp3) * (W_exp3 / float(W_exp3.sum())) + gamma_exp3 / k
            est_loss = loss_s / np.maximum(p_s, 1e-6)
            W_tilde = W_exp3 * np.exp(-eta_exp3 * est_loss)
            W_tilde_sum = float(W_tilde.sum())
            W_exp3 = (1.0 - alpha_share) * W_tilde + (alpha_share / k) * W_tilde_sum
            W_exp3 = np.maximum(W_exp3, 1e-12)
            W_exp3 /= float(W_exp3.sum())

            next_unobserved += 1

        w_hedge_t = (1.0 - alpha_mix) * W_hedge + alpha_mix / k
        p_exp3_t = (1.0 - gamma_exp3) * W_exp3 + gamma_exp3 / k

        hedge_out[t] = float(np.dot(w_hedge_t, Y_eval[t]))
        exp3_out[t] = float(np.dot(p_exp3_t, Y_eval[t]))

    return (
        pd.Series(hedge_out, index=eval_dates, dtype=np.float64),
        pd.Series(exp3_out, index=eval_dates, dtype=np.float64),
    )


def build_all_ensembles(
    oof_preds: pd.DataFrame,
    y_oof: pd.Series,
    eval_preds: pd.DataFrame,
    y_eval_true: pd.Series,
    return_end_dates: pd.Series,
) -> tuple[dict[str, pd.Series], dict[str, Any]]:
    """Build all 7 F7 multi-model ensemble predictions strictly causally."""
    aligned_oof, aligned_eval, _, _ = _align_predictions(oof_preds, y_oof, eval_preds)
    Y_oof = aligned_oof.to_numpy(dtype=np.float64)
    Y_eval = aligned_eval.to_numpy(dtype=np.float64)
    y_oof_arr = y_oof.to_numpy(dtype=np.float64)
    k = Y_oof.shape[1]

    # 1. Equal Weight
    w_eq = np.full(k, 1.0 / k, dtype=np.float64)
    p_eq = pd.Series(Y_eval @ w_eq, index=eval_preds.index, dtype=np.float64)

    # 2. Causal Inverse-MSE
    mses = np.mean((Y_oof - y_oof_arr[:, None]) ** 2, axis=0)
    inv_mse = 1.0 / np.maximum(mses, 1e-12)
    w_inv = inv_mse / float(inv_mse.sum())
    p_inv = pd.Series(Y_eval @ w_inv, index=eval_preds.index, dtype=np.float64)

    # 3. OOF NNLS
    w_nnls_raw, _ = nnls(Y_oof, y_oof_arr)
    w_nnls = w_nnls_raw / float(w_nnls_raw.sum()) if float(w_nnls_raw.sum()) > 1e-12 else w_eq
    p_nnls = pd.Series(Y_eval @ w_nnls, index=eval_preds.index, dtype=np.float64)

    # 4. OOF Simplex-Ridge
    w_sridge = _solve_simplex_ridge(Y_oof, y_oof_arr, l2_reg=1e-2)
    p_sridge = pd.Series(Y_eval @ w_sridge, index=eval_preds.index, dtype=np.float64)

    # 5. Causal OOF Rank Averaging
    p_rank = _causal_rank_average(oof_preds, y_oof, eval_preds, window=252)

    # 6 & 7. Online Discounted Hedge & Exp3.S
    p_hedge, p_exp3s = _online_hedge_and_exp3s(
        aligned_oof, y_oof, aligned_eval, y_eval_true, return_end_dates
    )

    ensembles = {
        "ens_equal": p_eq,
        "ens_inv_mse": p_inv,
        "ens_nnls": p_nnls,
        "ens_simplex_ridge": p_sridge,
        "ens_rank_avg": p_rank,
        "ens_online_hedge": p_hedge,
        "ens_exp3s": p_exp3s,
    }
    weights_meta = {
        "models": list(oof_preds.columns),
        "equal": w_eq.tolist(),
        "inv_mse": w_inv.tolist(),
        "nnls": w_nnls.tolist(),
        "simplex_ridge": w_sridge.tolist(),
    }
    return ensembles, weights_meta


# ---------------------------------------------------------------------------
# F9 7A & 7D: Causal Signal Calibration, Disagreement Shrinkage & Meta-Labeling
# ---------------------------------------------------------------------------

def causal_signal_calibration(
    oof_pred: pd.Series,
    y_oof: pd.Series,
    eval_pred: pd.Series,
    window: int = 252,
) -> pd.Series:
    """7A: Causal trailing 252d z-score + OOF-fitted bounded affine scaling."""
    combined = pd.concat([oof_pred, eval_pred])
    n_oof = len(oof_pred)
    n_total = len(combined)

    z_all = np.zeros(n_total, dtype=np.float64)
    vals = combined.to_numpy(dtype=np.float64)
    for idx in range(n_total):
        start = max(0, idx + 1 - window)
        hist = vals[start : idx + 1]
        mu = float(hist.mean())
        sd = max(float(hist.std(ddof=0)), 1e-8)
        z_all[idx] = (vals[idx] - mu) / sd

    z_oof = z_all[:n_oof]
    z_eval = z_all[n_oof:]
    y_oof_arr = y_oof.to_numpy(dtype=np.float64)
    std_y = max(float(y_oof_arr.std(ddof=0)), 1e-8)
    var_z = max(float(np.var(z_oof)), 1e-8)
    cov_zy = float(np.mean((z_oof - z_oof.mean()) * (y_oof_arr - y_oof_arr.mean())))
    slope_ols = cov_zy / var_z
    a = float(np.clip(slope_ols, 0.5 * std_y, 2.5 * std_y))
    b = float(np.clip(y_oof_arr.mean(), -0.001, 0.001))
    return pd.Series(a * z_eval + b, index=eval_pred.index, dtype=np.float64)


def disagreement_uncertainty_shrinkage(
    oof_preds: pd.DataFrame,
    y_oof: pd.Series,
    eval_preds: pd.DataFrame,
    beta: float = 1.0,
) -> pd.Series:
    """7D-1: Scale-aligned ensemble mean shrunk when cross-model disagreement exceeds OOF median."""
    aligned_oof, aligned_eval, _, _ = _align_predictions(oof_preds, y_oof, eval_preds)
    s_oof = aligned_oof.std(axis=1, ddof=0).to_numpy(dtype=np.float64)
    s_med = max(float(np.median(s_oof)), 1e-8)

    bar_y_eval = aligned_eval.mean(axis=1).to_numpy(dtype=np.float64)
    s_eval = aligned_eval.std(axis=1, ddof=0).to_numpy(dtype=np.float64)
    denom = 1.0 + beta * np.maximum(0.0, s_eval / s_med - 1.0)
    return pd.Series(bar_y_eval / denom, index=eval_preds.index, dtype=np.float64)


def meta_labeling_filter(
    features: pd.DataFrame,
    oof_preds: pd.DataFrame,
    y_oof: pd.Series,
    eval_preds: pd.DataFrame,
    threshold_bps: float = 0.001,
) -> pd.Series:
    """7D-2: OOF LogisticRegression meta-labeling probability confidence scaling."""
    aligned_oof, aligned_eval, _, _ = _align_predictions(oof_preds, y_oof, eval_preds)
    bar_oof = aligned_oof.mean(axis=1).to_numpy(dtype=np.float64)
    s_oof = aligned_oof.std(axis=1, ddof=0).to_numpy(dtype=np.float64)
    bar_eval = aligned_eval.mean(axis=1).to_numpy(dtype=np.float64)
    s_eval = aligned_eval.std(axis=1, ddof=0).to_numpy(dtype=np.float64)

    feat_cols = list(LIGHTGBM_FEATURES)
    X_oof_raw = np.column_stack([
        features.loc[oof_preds.index, feat_cols].to_numpy(dtype=np.float64),
        np.abs(bar_oof),
        s_oof,
        bar_oof,
    ])
    X_eval_raw = np.column_stack([
        features.loc[eval_preds.index, feat_cols].to_numpy(dtype=np.float64),
        np.abs(bar_eval),
        s_eval,
        bar_eval,
    ])
    mu = X_oof_raw.mean(axis=0)
    sd = np.where(X_oof_raw.std(axis=0, ddof=0) > 1e-8, X_oof_raw.std(axis=0, ddof=0), 1.0)
    X_oof_std = (X_oof_raw - mu) / sd
    X_eval_std = (X_eval_raw - mu) / sd

    y_meta = (y_oof.to_numpy(dtype=np.float64) * np.sign(bar_oof) > threshold_bps).astype(int)
    if len(np.unique(y_meta)) < 2:
        p_eval = np.full(len(eval_preds), float(y_meta.mean()), dtype=np.float64)
    else:
        clf = LogisticRegression(C=0.5, max_iter=500, random_state=42)
        clf.fit(X_oof_std, y_meta)
        p_eval = clf.predict_proba(X_eval_std)[:, 1]

    scale = np.clip(2.0 * p_eval - 0.2, 0.0, 1.2)
    return pd.Series(bar_eval * scale, index=eval_preds.index, dtype=np.float64)
