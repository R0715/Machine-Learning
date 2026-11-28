"""Core implementations of all 4 model families (Ridge, LightGBM, TQNet, PatchTST) with F2/F3/F6/F9 hooks."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any, Sequence

import numpy as np
import pandas as pd
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import HuberRegressor, Ridge
import torch
from torch import nn
import torch.nn.functional as F

from d_group_experiments import ML_REPO_ROOT  # noqa: F401

from lightgbm import LGBMRegressor, early_stopping  # noqa: E402
from vendor.patchtst.models.PatchTST import Model as OfficialPatchTST  # noqa: E402
from vendor.tqnet.TQNet import Model as OfficialTQNet  # noqa: E402


def resolve_torch_device(device_arg: str = "cpu", cpu_threads: int = 4) -> torch.device:
    """Resolve torch device and configure deterministic CPU execution."""
    torch.set_num_threads(cpu_threads)
    if device_arg == "auto":
        chosen = "mps" if torch.backends.mps.is_available() else "cpu"
    else:
        chosen = device_arg
    if chosen == "mps" and not torch.backends.mps.is_available():
        chosen = "cpu"
    device = torch.device(chosen)
    if device.type == "cpu":
        torch.use_deterministic_algorithms(True)
    else:
        torch.use_deterministic_algorithms(False)
    return device


class InputOnlyRevIN(nn.Module):
    """Causal per-window RevIN applied strictly along the lookback axis dim=1 (NO denorm)."""

    def __init__(
        self,
        num_features: int,
        eps: float = 1e-5,
        affine: bool = True,
        subtract_last: bool = False,
    ) -> None:
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.affine = affine
        self.subtract_last = subtract_last
        if self.affine:
            self.affine_weight = nn.Parameter(torch.ones(num_features))
            self.affine_bias = nn.Parameter(torch.zeros(num_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, L, C]. Normalize per sample strictly along dim=1 (causal window [t-L+1..t]).
        if self.subtract_last:
            center = x[:, -1:, :].detach()
        else:
            center = x.mean(dim=1, keepdim=True).detach()
        var = torch.var(x, dim=1, keepdim=True, unbiased=False).detach()
        stdev = torch.sqrt(var + self.eps)
        x_norm = (x - center) / stdev
        if self.affine:
            x_norm = x_norm * self.affine_weight + self.affine_bias
        return x_norm


class TQNetModule(nn.Module):
    """Clean TQNet wrapper supporting causal InputOnlyRevIN and 1D/2D (MTL) head."""

    def __init__(
        self,
        num_features: int,
        lookback: int = 64,
        cycle: int = 20,
        output_dim: int = 1,
        use_input_revin: bool = False,
    ) -> None:
        super().__init__()
        if lookback < 4 or lookback % 4 != 0:
            raise ValueError("TQNet lookback must be a positive multiple of 4.")
        self.cycle = cycle
        self.output_dim = output_dim
        self.input_revin = InputOnlyRevIN(num_features) if use_input_revin else None
        self.backbone = OfficialTQNet(
            SimpleNamespace(
                seq_len=lookback,
                pred_len=1,
                enc_in=num_features,
                cycle=cycle,
                model_type="mlp",
                d_model=32,
                dropout=0.1,
                use_revin=False,  # Always disable vendor channel denorm!
            )
        )
        self.head = nn.Linear(num_features, output_dim)

    def forward(self, x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        if self.input_revin is not None:
            x = self.input_revin(x)
        cycle_index = (positions.to(device=x.device, dtype=torch.long) + 1) % self.cycle
        channels = self.backbone(x, cycle_index)[:, 0, :]
        out = self.head(channels)
        return out.squeeze(-1) if self.output_dim == 1 else out


class PatchTSTModule(nn.Module):
    """Clean PatchTST wrapper supporting causal InputOnlyRevIN, decomposition=True, and 1D/2D head."""

    def __init__(
        self,
        num_features: int,
        lookback: int = 64,
        output_dim: int = 1,
        use_input_revin: bool = False,
        decomposition: bool = False,
        kernel_size: int = 25,
    ) -> None:
        super().__init__()
        self.output_dim = output_dim
        self.input_revin = InputOnlyRevIN(num_features) if use_input_revin else None
        patch_len = min(8, lookback)
        config = SimpleNamespace(
            enc_in=num_features,
            seq_len=lookback,
            pred_len=1,
            e_layers=3,
            n_heads=4,
            d_model=32,
            d_ff=64,
            dropout=0.1,
            fc_dropout=0.0,
            head_dropout=0.0,
            individual=False,
            patch_len=patch_len,
            stride=max(1, patch_len // 2),
            padding_patch="end",
            revin=False,  # Always disable vendor channel denorm!
            affine=False,
            subtract_last=False,
            decomposition=decomposition,
            kernel_size=kernel_size,
        )
        self.patchtst = OfficialPatchTST(config)
        self.return_head = nn.Linear(num_features, output_dim)

    def forward(self, x: torch.Tensor, positions: torch.Tensor | None = None) -> torch.Tensor:
        if self.input_revin is not None:
            x = self.input_revin(x)
        per_channel = self.patchtst(x).squeeze(1)
        out = self.return_head(per_channel)
        return out.squeeze(-1) if self.output_dim == 1 else out


# ---------------------------------------------------------------------------
# F3 Volatility & WLS Helpers (strictly train-fitted statistics)
# ---------------------------------------------------------------------------

def compute_vol_floor(vol_series: pd.Series, train_dates: pd.DatetimeIndex, q: float = 0.10) -> float:
    train_vol = vol_series.loc[train_dates].to_numpy(dtype=float)
    if not np.isfinite(train_vol).all():
        raise ValueError("Training volatility contains NaN/Inf.")
    return max(float(np.quantile(train_vol, q)), 1e-6)


def compute_floored_vol(
    vol_series: pd.Series,
    train_dates: pd.DatetimeIndex,
    target_dates: pd.DatetimeIndex,
    q: float = 0.10,
) -> np.ndarray:
    floor = compute_vol_floor(vol_series, train_dates, q=q)
    vals = vol_series.loc[target_dates].to_numpy(dtype=float)
    if not np.isfinite(vals).all():
        raise ValueError("Target volatility contains NaN/Inf.")
    return np.maximum(vals, floor)


def compute_wls_weights(
    vol_series: pd.Series,
    train_dates: pd.DatetimeIndex,
    q_floor: float = 0.10,
    q_low: float = 0.05,
    q_high: float = 0.95,
) -> np.ndarray:
    """Compute clipped [q05, q95] & mean-1 normalized 1/sigma_t^2 sample weights strictly on train_dates."""
    sigma = compute_floored_vol(vol_series, train_dates, train_dates, q=q_floor)
    raw = 1.0 / (sigma ** 2)
    low, high = float(np.quantile(raw, q_low)), float(np.quantile(raw, q_high))
    clipped = np.clip(raw, low, high)
    mean_w = float(clipped.mean())
    return clipped / max(mean_w, 1e-12)


def winsorize_train_labels(y_train: np.ndarray, q_low: float = 0.02, q_high: float = 0.98) -> np.ndarray:
    lo, hi = float(np.quantile(y_train, q_low)), float(np.quantile(y_train, q_high))
    return np.clip(y_train, lo, hi)


# ---------------------------------------------------------------------------
# Tabular Model Fitters (Ridge & LightGBM)
# ---------------------------------------------------------------------------

def fit_predict_ridge(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_eval: np.ndarray,
    *,
    sample_weight: np.ndarray | None = None,
    loss_mode: str = "mse",
    alpha: float = 5000.0,
    mtl_mode: str | None = None,
    y_close_train: np.ndarray | None = None,
    vol_train: np.ndarray | None = None,
    vol_eval: np.ndarray | None = None,
    label_winsor: bool = False,
    bagging_members: int = 1,
    subspace_cols: int = 10,
    row_frac: float = 0.80,
    seed: int = 42,
) -> np.ndarray:
    """Genuine Ridge / Huber / MTL / Subspace-Bagging fitter & predictor."""
    y_tr = np.asarray(y_train, dtype=np.float64).copy()
    if label_winsor:
        y_tr = winsorize_train_labels(y_tr, 0.02, 0.98)

    if vol_train is not None:
        if vol_eval is None:
            raise ValueError("vol_eval required when vol_train is provided.")
        y_tr = y_tr / vol_train

    if bagging_members > 1:
        rng = np.random.default_rng(seed)
        n_rows, n_cols = x_train.shape
        k_cols = min(subspace_cols, n_cols)
        k_rows = max(20, int(round(row_frac * n_rows)))
        preds = np.zeros(len(x_eval), dtype=np.float64)
        for _ in range(bagging_members):
            col_idx = np.sort(rng.choice(n_cols, size=k_cols, replace=False))
            row_idx = np.sort(rng.choice(n_rows, size=k_rows, replace=False))
            sw_sub = sample_weight[row_idx] if sample_weight is not None else None
            model = Ridge(alpha=alpha)
            model.fit(x_train[np.ix_(row_idx, col_idx)], y_tr[row_idx], sample_weight=sw_sub)
            preds += model.predict(x_eval[:, col_idx])
        pred = preds / bagging_members
    elif mtl_mode == "pls_ridge":
        if y_close_train is None:
            raise ValueError("y_close_train required for mtl_mode='pls_ridge'.")
        y_cl = np.asarray(y_close_train, dtype=np.float64).copy()
        if label_winsor:
            y_cl = winsorize_train_labels(y_cl, 0.02, 0.98)
        mu_t, std_t = float(y_tr.mean()), max(float(y_tr.std(ddof=0)), 1e-8)
        mu_c, std_c = float(y_cl.mean()), max(float(y_cl.std(ddof=0)), 1e-8)
        Y_std = np.column_stack([(y_tr - mu_t) / std_t, (y_cl - mu_c) / std_c])
        pls = PLSRegression(n_components=min(6, x_train.shape[1]))
        pls.fit(x_train, Y_std)
        t_train = pls.transform(x_train)
        t_eval = pls.transform(x_eval)
        reg = Ridge(alpha=500.0)
        reg.fit(t_train, (y_tr - mu_t) / std_t, sample_weight=sample_weight)
        pred = reg.predict(t_eval) * std_t + mu_t
    elif mtl_mode == "aux_blend":
        if y_close_train is None:
            raise ValueError("y_close_train required for mtl_mode='aux_blend'.")
        y_cl = np.asarray(y_close_train, dtype=np.float64)
        y_mix = 0.75 * y_tr + 0.25 * y_cl
        reg = Ridge(alpha=alpha)
        reg.fit(x_train, y_mix, sample_weight=sample_weight)
        pred = reg.predict(x_eval)
    elif loss_mode == "huber":
        mu_y = float(y_tr.mean())
        std_y = max(float(y_tr.std(ddof=0)), 1e-8)
        y_std = (y_tr - mu_y) / std_y
        huber = HuberRegressor(alpha=alpha, epsilon=1.35, max_iter=500)
        huber.fit(x_train, y_std, sample_weight=sample_weight)
        pred = huber.predict(x_eval) * std_y + mu_y
    else:
        reg = Ridge(alpha=alpha)
        reg.fit(x_train, y_tr, sample_weight=sample_weight)
        pred = reg.predict(x_eval)

    if vol_eval is not None:
        pred = pred * vol_eval
    return np.asarray(pred, dtype=np.float64)


def fit_predict_lgbm(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    x_eval: np.ndarray,
    *,
    sample_weight: np.ndarray | None = None,
    objective: str = "regression",
    vol_train: np.ndarray | None = None,
    vol_val: np.ndarray | None = None,
    vol_eval: np.ndarray | None = None,
    label_winsor: bool = False,
    bagging_seeds: Sequence[int] | None = None,
    colsample_bytree: float = 0.8,
    subsample: float = 0.8,
    seed: int = 42,
    n_jobs: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Genuine LightGBM fitter returning (eval_pred, val_pred)."""
    y_tr = np.asarray(y_train, dtype=np.float64).copy()
    y_va = np.asarray(y_val, dtype=np.float64).copy()
    if label_winsor:
        y_tr = winsorize_train_labels(y_tr, 0.02, 0.98)

    if vol_train is not None:
        if vol_val is None or vol_eval is None:
            raise ValueError("vol_val and vol_eval required when vol_train is given.")
        y_tr = y_tr / vol_train
        y_va = y_va / vol_val

    seeds = list(bagging_seeds) if bagging_seeds is not None else [seed]
    eval_preds = np.zeros(len(x_eval), dtype=np.float64)
    val_preds = np.zeros(len(x_val), dtype=np.float64)

    for s in seeds:
        params: dict[str, Any] = {
            "objective": objective,
            "n_estimators": 500,
            "learning_rate": 0.05,
            "num_leaves": 31,
            "max_depth": 4,
            "min_child_samples": 20,
            "subsample": subsample,
            "subsample_freq": 1,
            "colsample_bytree": colsample_bytree,
            "reg_lambda": 1.0,
            "random_state": int(s),
            "n_jobs": n_jobs,
            "verbosity": -1,
            "device_type": "cpu",
        }
        if objective == "huber":
            huber_alpha = max(
                float(np.quantile(np.abs(y_tr - np.median(y_tr)), 0.90)),
                1e-6,
            )
            params["alpha"] = huber_alpha

        model = LGBMRegressor(**params)
        model.fit(
            x_train,
            y_tr,
            sample_weight=sample_weight,
            eval_set=[(x_val, y_va)],
            eval_metric="l2",
            callbacks=[early_stopping(50, verbose=False)],
        )
        eval_preds += model.predict(x_eval)
        val_preds += model.predict(x_val)

    eval_pred = eval_preds / len(seeds)
    val_pred = val_preds / len(seeds)
    if vol_eval is not None:
        eval_pred = eval_pred * vol_eval
        val_pred = val_pred * vol_val
    return np.asarray(eval_pred, dtype=np.float64), np.asarray(val_pred, dtype=np.float64)


# ---------------------------------------------------------------------------
# Sequence Model Fitter (TQNet & PatchTST)
# ---------------------------------------------------------------------------

def _batch_pearson_ic_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    pred_c = pred - pred.mean()
    targ_c = target - target.mean()
    denom = torch.sqrt((pred_c ** 2).sum() + 1e-8) * torch.sqrt((targ_c ** 2).sum() + 1e-8)
    ic = (pred_c * targ_c).sum() / denom
    return 1.0 - ic


def _soft_sharpe_loss(
    pred_std: torch.Tensor,
    target_std: torch.Tensor,
    raw_y: torch.Tensor,
    kappa: float = 2.0,
    anchor_weight: float = 0.2,
) -> torch.Tensor:
    weights = torch.sigmoid(kappa * pred_std)
    batch_ret = weights * raw_y
    mean_r = batch_ret.mean()
    std_r = torch.sqrt(batch_ret.var(unbiased=False) + 1e-8)
    sharpe_term = -mean_r / std_r
    anchor = F.smooth_l1_loss(pred_std, target_std, beta=1.0)
    return sharpe_term + anchor_weight * anchor


@dataclass
class SeqFitOutput:
    eval_pred: np.ndarray
    val_pred: np.ndarray
    best_epoch: int
    completed_epochs: int
    best_state_dict: dict[str, torch.Tensor]


def fit_predict_sequence(
    model_name: str,
    x_train: np.ndarray,
    pos_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    pos_val: np.ndarray,
    y_val: np.ndarray,
    x_eval: np.ndarray,
    pos_eval: np.ndarray,
    *,
    device: torch.device,
    seed: int = 42,
    batch_size: int = 128,
    max_epochs: int | None = None,
    patience: int = 4,
    lr_scale: float = 1.0,
    loss_mode: str = "mse",
    use_input_revin: bool = False,
    decomposition: bool = False,
    kernel_size: int = 25,
    vol_train: np.ndarray | None = None,
    vol_val: np.ndarray | None = None,
    vol_eval: np.ndarray | None = None,
    sample_weight_train: np.ndarray | None = None,
    y_close_train: np.ndarray | None = None,
    label_winsor: bool = False,
    feature_keep_mask: np.ndarray | None = None,
    init_state_dict: dict[str, torch.Tensor] | None = None,
) -> SeqFitOutput:
    """Train TQNet or PatchTST deterministically with early stopping on unscaled val_rmse."""
    torch.manual_seed(seed)
    generator = torch.Generator(device="cpu").manual_seed(seed)

    num_features = x_train.shape[-1]
    lookback = x_train.shape[1]
    output_dim = 2 if loss_mode == "mtl" else 1

    if model_name == "tqnet":
        model: nn.Module = TQNetModule(
            num_features=num_features,
            lookback=lookback,
            cycle=20,
            output_dim=output_dim,
            use_input_revin=use_input_revin,
        ).to(device)
        base_lr = 3e-4 * lr_scale
        optimizer = torch.optim.Adam(model.parameters(), lr=base_lr, weight_decay=0.0)
        default_epochs = 20
    elif model_name == "patchtst":
        model = PatchTSTModule(
            num_features=num_features,
            lookback=lookback,
            output_dim=output_dim,
            use_input_revin=use_input_revin,
            decomposition=decomposition,
            kernel_size=kernel_size,
        ).to(device)
        base_lr = 3e-4 * lr_scale
        optimizer = torch.optim.AdamW(model.parameters(), lr=base_lr, weight_decay=1e-3)
        default_epochs = 15
    else:
        raise ValueError(f"Unknown sequence model: {model_name}")

    if init_state_dict is not None:
        model.load_state_dict(init_state_dict)

    n_epochs = default_epochs if max_epochs is None else int(max_epochs)

    # Optional feature subspace masking (zeroes dropped channels consistently in train/val/eval)
    if feature_keep_mask is not None:
        mask_arr = np.asarray(feature_keep_mask, dtype=np.float32).reshape(1, 1, num_features)
        x_train = x_train * mask_arr
        x_val = x_val * mask_arr
        x_eval = x_eval * mask_arr

    y_tr = np.asarray(y_train, dtype=np.float64).copy()
    if label_winsor:
        y_tr = winsorize_train_labels(y_tr, 0.02, 0.98)

    if vol_train is not None:
        if vol_val is None or vol_eval is None:
            raise ValueError("vol_val and vol_eval required when vol_train is provided.")
        y_tr_scaled_vol = y_tr / vol_train
    else:
        y_tr_scaled_vol = y_tr

    target_mean = float(y_tr_scaled_vol.mean())
    target_std = max(float(y_tr_scaled_vol.std(ddof=0)), 1e-8)

    x_tr_t = torch.as_tensor(x_train, dtype=torch.float32, device=device)
    p_tr_t = torch.as_tensor(pos_train, dtype=torch.int64, device=device)
    z_tr_t = torch.as_tensor((y_tr_scaled_vol - target_mean) / target_std, dtype=torch.float32, device=device)
    raw_y_tr_t = torch.as_tensor(y_tr_scaled_vol, dtype=torch.float32, device=device)

    sw_tr_t = (
        torch.as_tensor(sample_weight_train, dtype=torch.float32, device=device)
        if sample_weight_train is not None
        else None
    )

    if loss_mode == "mtl":
        if y_close_train is None:
            raise ValueError("y_close_train required for loss_mode='mtl'.")
        y_cl = np.asarray(y_close_train, dtype=np.float64).copy()
        if label_winsor:
            y_cl = winsorize_train_labels(y_cl, 0.02, 0.98)
        if vol_train is not None:
            y_cl = y_cl / vol_train
        close_mean = float(y_cl.mean())
        close_std = max(float(y_cl.std(ddof=0)), 1e-8)
        z_cl_t = torch.as_tensor((y_cl - close_mean) / close_std, dtype=torch.float32, device=device)
    else:
        z_cl_t = None

    x_val_t = torch.as_tensor(x_val, dtype=torch.float32, device=device)
    p_val_t = torch.as_tensor(pos_val, dtype=torch.int64, device=device)
    x_eval_t = torch.as_tensor(x_eval, dtype=torch.float32, device=device)
    p_eval_t = torch.as_tensor(pos_eval, dtype=torch.int64, device=device)

    y_val_arr = np.asarray(y_val, dtype=np.float64)

    @torch.no_grad()
    def _predict_tensor(x_t: torch.Tensor, p_t: torch.Tensor, vol_arr: np.ndarray | None) -> np.ndarray:
        model.eval()
        if len(x_t) == 0:
            return np.empty((0,), dtype=np.float64)
        chunks = []
        eval_bs = max(batch_size, 512)
        for s in range(0, len(x_t), eval_bs):
            out = model(x_t[s : s + eval_bs], p_t[s : s + eval_bs])
            if output_dim == 2:
                out = out[:, 0]
            chunks.append(out)
        raw_out = torch.cat(chunks).detach().cpu().numpy().astype(np.float64)
        pred = raw_out * target_std + target_mean
        if vol_arr is not None:
            pred = pred * vol_arr
        return pred

    def _build_batches(order: torch.Tensor) -> list[torch.Tensor]:
        batches = list(order.split(batch_size))
        if len(batches) >= 2 and len(batches[-1]) < 16 and loss_mode in ("hybrid_ic", "soft_sharpe"):
            batches[-2] = torch.cat([batches[-2], batches[-1]])
            batches.pop()
        return batches

    best_rmse = float("inf")
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    completed_epochs = 0

    for epoch in range(1, n_epochs + 1):
        completed_epochs = epoch
        model.train()
        order = torch.randperm(len(x_tr_t), generator=generator).to(device)
        for rows in _build_batches(order):
            optimizer.zero_grad(set_to_none=True)
            out = model(x_tr_t[rows], p_tr_t[rows])
            if loss_mode == "mse":
                loss = F.mse_loss(out, z_tr_t[rows])
            elif loss_mode == "weighted_mse":
                if sw_tr_t is None:
                    raise ValueError("sample_weight_train required for weighted_mse.")
                loss = (sw_tr_t[rows] * (out - z_tr_t[rows]) ** 2).mean()
            elif loss_mode == "smooth_l1":
                loss = F.smooth_l1_loss(out, z_tr_t[rows], beta=1.0)
            elif loss_mode == "hybrid_ic":
                sl1 = F.smooth_l1_loss(out, z_tr_t[rows], beta=1.0)
                ic_term = _batch_pearson_ic_loss(out, z_tr_t[rows]) if len(rows) >= 8 else 0.0
                loss = sl1 + 0.3 * ic_term
            elif loss_mode == "soft_sharpe":
                loss = _soft_sharpe_loss(out, z_tr_t[rows], raw_y_tr_t[rows], kappa=2.0, anchor_weight=0.2)
            elif loss_mode == "mtl":
                loss = (
                    F.smooth_l1_loss(out[:, 0], z_tr_t[rows], beta=1.0)
                    + 0.5 * F.smooth_l1_loss(out[:, 1], z_cl_t[rows], beta=1.0)
                )
            else:
                raise ValueError(f"Unsupported loss_mode: {loss_mode}")

            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        val_pred = _predict_tensor(x_val_t, p_val_t, vol_val)
        rmse = float(np.sqrt(np.mean((val_pred - y_val_arr) ** 2)))
        if not np.isfinite(rmse):
            raise RuntimeError(f"{model_name} produced non-finite val_rmse at epoch {epoch}.")
        if rmse < best_rmse:
            best_rmse = rmse
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if epoch - best_epoch >= patience:
            break

    if best_state is None:
        raise RuntimeError(f"{model_name} failed to produce a valid checkpoint.")
    model.load_state_dict(best_state)
    final_val = _predict_tensor(x_val_t, p_val_t, vol_val)
    final_eval = _predict_tensor(x_eval_t, p_eval_t, vol_eval)

    return SeqFitOutput(
        eval_pred=final_eval,
        val_pred=final_val,
        best_epoch=best_epoch,
        completed_epochs=completed_epochs,
        best_state_dict=best_state,
    )
