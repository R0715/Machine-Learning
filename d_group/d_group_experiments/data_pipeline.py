"""Leak-free data loading, feature construction, fold/inner splitting, scaling, and seq64 builders."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Sequence

import numpy as np
import pandas as pd

from d_group_experiments import ML_REPO_ROOT

from src.data import build_sequence  # noqa: E402
from src.features import build_features  # noqa: E402
from src.tuning_data import INPUT_SETS  # noqa: E402

from d_group_experiments.anti_leakage import (  # noqa: E402
    HARD_CUTOFF_DATE,
    assert_max_date_cutoff,
    assert_purged_split,
    verify_frozen_assets,
)

LIGHTGBM_FEATURES: tuple[str, ...] = tuple(INPUT_SETS["full16"])
RIDGE_FEATURES: tuple[str, ...] = tuple(INPUT_SETS["reduced13"])
REGIME_FEATURES: tuple[str, ...] = (
    "ret_vol_20",
    "ret_20",
    "volume_rel_20",
    "true_range_pct_mean_14",
)
FOLD_BOUNDARIES: tuple[str, ...] = (
    "2022-01-01",
    "2023-01-01",
    "2024-01-01",
    "2025-01-01",
    "2025-10-10",
)
PRE2022_BOUNDARIES: tuple[str, ...] = (
    "2019-01-01",
    "2020-01-01",
    "2021-01-01",
    "2022-01-01",
)


@dataclass(frozen=True)
class FoldSpec:
    name: str
    train_dates: pd.DatetimeIndex
    eval_dates: pd.DatetimeIndex
    backtest_start: pd.Timestamp
    backtest_end: pd.Timestamp


@dataclass(frozen=True)
class InnerSplit:
    train_dates: pd.DatetimeIndex
    val_dates: pd.DatetimeIndex


@dataclass
class PreparedData:
    prices: pd.DataFrame
    features: pd.DataFrame
    targets: pd.DataFrame
    volatilities: pd.DataFrame
    usable_dates: pd.DatetimeIndex
    outer_folds: list[FoldSpec]
    pre2022_subfolds: list[FoldSpec]
    val_2024_2025: FoldSpec
    verified_hashes: dict[str, str]


def load_clean_prices(
    repo_root: Path = ML_REPO_ROOT,
    cutoff: pd.Timestamp = HARD_CUTOFF_DATE,
) -> pd.DataFrame:
    """Load clean_prices.csv and filter immediately to date <= 2025-10-10."""
    prices_path = repo_root / "data/clean_prices.csv"
    df = pd.read_csv(
        prices_path,
        encoding="utf-8-sig",
        index_col="date",
        parse_dates=["date"],
        float_precision="round_trip",
    )
    df.index = pd.DatetimeIndex(df.index, name="date")
    filtered = df.loc[df.index <= cutoff].copy()
    assert_max_date_cutoff(filtered.index, cutoff=cutoff, label="clean_prices")
    return filtered


def compute_targets(prices: pd.DataFrame) -> pd.DataFrame:
    """Align close_ret (t->t+1 close) and trade_ret (t+1 open -> t+2 open)."""
    assert_max_date_cutoff(prices.index, label="targets_prices")
    sessions = prices.index.to_series()
    df = pd.DataFrame(
        {
            "price_target_date": sessions.shift(-1),
            "return_start_date": sessions.shift(-1),
            "return_end_date": sessions.shift(-2),
            "close_ret": prices["close"].shift(-1) / prices["close"] - 1.0,
            "trade_ret": prices["open"].shift(-2) / prices["open"].shift(-1) - 1.0,
        },
        index=prices.index,
    )
    return df


def compute_causal_volatilities(features: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly causal ret_vol_20 and EWMA volatility (span=20)."""
    ret_vol_20 = features["ret_vol_20"].astype(float)
    ewma_vol_20 = (
        features["ret_1"]
        .astype(float)
        .ewm(span=20, min_periods=20, adjust=False)
        .std(bias=True)
    )
    return pd.DataFrame(
        {"ret_vol_20": ret_vol_20, "ewma_vol_20": ewma_vol_20},
        index=features.index,
    )


def build_fold_calendar(
    prices: pd.DataFrame,
    boundaries: Sequence[str] = FOLD_BOUNDARIES,
) -> pd.DataFrame:
    """Reproduce folds.csv exact calendar (< 2025-10-10)."""
    cutoffs = pd.to_datetime(list(boundaries))
    historical = prices.loc[prices.index < cutoffs[-1]]
    assert_max_date_cutoff(historical.index, cutoff=HARD_CUTOFF_DATE, label="fold_calendar")
    features = build_features(historical).loc[:, list(LIGHTGBM_FEATURES)]
    targets = compute_targets(historical)
    usable = np.isfinite(features).all(axis=1) & targets["trade_ret"].notna()
    labels = targets.loc[usable]

    rows = []
    for start, end in zip(cutoffs[:-1], cutoffs[1:]):
        train = labels.loc[labels["return_end_date"] < start]
        evaluation = labels.loc[(labels.index >= start) & (labels["return_end_date"] < end)]
        days = historical.index[(historical.index >= start) & (historical.index < end)]
        if train.empty or evaluation.empty or not evaluation.index.equals(days[:-2]):
            raise ValueError(f"Fold {start.year} missing complete features or labels.")
        rows.append(
            {
                "fold": str(start.year),
                "train_signal_first": train.index[0],
                "train_signal_last": train.index[-1],
                "train_label_end_last": train["return_end_date"].iloc[-1],
                "train_rows": len(train),
                "eval_signal_first": evaluation.index[0],
                "eval_signal_last": evaluation.index[-1],
                "eval_label_end_last": evaluation["return_end_date"].iloc[-1],
                "eval_rows": len(evaluation),
                "backtest_start": days[0],
                "backtest_end": days[-1],
            }
        )
    return pd.DataFrame(rows)


def _build_fold_specs_from_boundaries(
    prices: pd.DataFrame,
    targets: pd.DataFrame,
    usable_dates: pd.DatetimeIndex,
    boundaries: Sequence[str],
    strict_end_lt: bool = True,
) -> list[FoldSpec]:
    cutoffs = pd.to_datetime(list(boundaries))
    labels = targets.loc[usable_dates]
    specs: list[FoldSpec] = []
    for start, end in zip(cutoffs[:-1], cutoffs[1:]):
        train_mask = labels["return_end_date"] < start
        if strict_end_lt:
            eval_mask = (labels.index >= start) & (labels["return_end_date"] < end)
            days = prices.index[(prices.index >= start) & (prices.index < end)]
        else:
            eval_mask = (labels.index >= start) & (labels["return_end_date"] <= end)
            days = prices.index[(prices.index >= start) & (prices.index <= end)]
        train_dates = labels.index[train_mask]
        eval_dates = labels.index[eval_mask]
        assert_purged_split(
            train_dates=train_dates,
            train_return_end_dates=targets["return_end_date"],
            eval_first_date=eval_dates[0],
            min_purge_days=2,
            embargo_days=0,
            trading_calendar=prices.index,
            label=f"outer_{start.year}",
        )
        if not eval_dates.equals(days[:-2]):
            raise ValueError(f"Fold {start.year} eval_dates != days[:-2].")
        specs.append(
            FoldSpec(
                name=str(start.year),
                train_dates=train_dates,
                eval_dates=eval_dates,
                backtest_start=days[0],
                backtest_end=days[-1],
            )
        )
    return specs


def build_val_2024_2025_split(
    prices: pd.DataFrame,
    targets: pd.DataFrame,
    usable_dates: pd.DatetimeIndex,
) -> FoldSpec:
    """Construct the official validation slice: 2024-10-11 .. 2025-10-10 (3464/241)."""
    start = pd.Timestamp("2024-10-11")
    end = pd.Timestamp("2025-10-10")
    labels = targets.loc[usable_dates]
    train_dates = labels.index[labels["return_end_date"] < start]
    eval_dates = labels.index[(labels.index >= start) & (labels["return_end_date"] <= end)]
    days = prices.index[(prices.index >= start) & (prices.index <= end)]
    assert_purged_split(
        train_dates=train_dates,
        train_return_end_dates=targets["return_end_date"],
        eval_first_date=eval_dates[0],
        min_purge_days=2,
        embargo_days=0,
        trading_calendar=prices.index,
        label="val_2024_2025",
    )
    if len(train_dates) != 3464 or len(eval_dates) != 241 or not eval_dates.equals(days[:-2]):
        raise AssertionError(
            f"val_2024_2025 mismatch: train={len(train_dates)}, eval={len(eval_dates)}"
        )
    return FoldSpec(
        name="val_2024_2025",
        train_dates=train_dates,
        eval_dates=eval_dates,
        backtest_start=days[0],
        backtest_end=days[-1],
    )


def make_purged_inner_split(
    train_dates: pd.DatetimeIndex,
    return_end_dates: pd.Series,
    trading_calendar: pd.DatetimeIndex,
    val_len: int = 252,
    embargo_days: int = 5,
) -> InnerSplit:
    """Split train_dates chronologically into purged + embargoed train_inner & val_inner.

    Guarantees >=2d purge + embargo_days skipped signal days (default >= 7 skipped days,
    so idx(val_first) - idx(train_inner_last) >= 8).
    """
    n_total = len(train_dates)
    if n_total < 400:
        effective_val = max(60, int(0.15 * n_total))
    else:
        effective_val = min(val_len, max(180, int(0.20 * n_total)))
    val_dates = train_dates[-effective_val:]
    t_val_first = val_dates[0]
    val_first_pos = int(trading_calendar.get_loc(t_val_first))
    max_train_pos = val_first_pos - (1 + 2 + embargo_days)

    train_pos = trading_calendar.get_indexer(train_dates[:-effective_val])
    ret_ends = pd.to_datetime(return_end_dates.loc[train_dates[:-effective_val]])
    keep_mask = (ret_ends.to_numpy() < np.datetime64(t_val_first)) & (train_pos <= max_train_pos)
    inner_train = train_dates[:-effective_val][keep_mask]

    assert_purged_split(
        train_dates=inner_train,
        train_return_end_dates=return_end_dates,
        eval_first_date=t_val_first,
        min_purge_days=2,
        embargo_days=embargo_days,
        trading_calendar=trading_calendar,
        label="inner_split",
    )
    return InnerSplit(train_dates=inner_train, val_dates=val_dates)


def fit_scaler_and_transform(
    features_history: pd.DataFrame,
    columns: Sequence[str],
    fit_dates: pd.DatetimeIndex,
    max_transform_date: pd.Timestamp | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Fit [1%, 99%] winsorization + z-score scaler strictly on fit_dates, then transform causally."""
    cols = list(columns)
    assert_max_date_cutoff(fit_dates, label="scaler_fit_dates")
    fitting = features_history.loc[fit_dates, cols].astype(float)
    if not np.isfinite(fitting.to_numpy()).all():
        raise ValueError("Scaler fit_dates contain NaN or Inf.")

    lower = fitting.quantile(0.01)
    upper = fitting.quantile(0.99)
    clipped = fitting.clip(lower=lower, upper=upper, axis=1)
    mean = clipped.mean()
    scale = clipped.std(ddof=0).replace(0.0, 1.0)

    if max_transform_date is not None:
        assert_max_date_cutoff([max_transform_date], label="max_transform_date")
        src = features_history.loc[:max_transform_date, cols].astype(float)
    else:
        src = features_history.loc[:, cols].astype(float)

    transformed = (src.clip(lower=lower, upper=upper, axis=1) - mean) / scale
    recipe = {
        "columns": cols,
        "fit_start": fit_dates[0].strftime("%Y-%m-%d"),
        "fit_end": fit_dates[-1].strftime("%Y-%m-%d"),
        "fit_rows": len(fitting),
        "clip_lower": lower.to_dict(),
        "clip_upper": upper.to_dict(),
        "mean": mean.to_dict(),
        "scale": scale.to_dict(),
    }
    return transformed, recipe


def build_seq64(
    scaled_history: pd.DataFrame,
    signal_dates: pd.DatetimeIndex,
    lookback: int = 64,
) -> tuple[np.ndarray, np.ndarray, pd.DatetimeIndex]:
    """Construct causal 64-day sequences strictly <= each signal date."""
    if len(signal_dates) == 0:
        return (
            np.empty((0, lookback, scaled_history.shape[1]), dtype=np.float32),
            np.empty((0,), dtype=np.int64),
            signal_dates,
        )
    assert_max_date_cutoff(signal_dates, label="seq64_signal_dates")
    causal_history = scaled_history.loc[: signal_dates[-1]]
    windows, positions, kept_dates = build_sequence(causal_history, signal_dates, lookback)
    if len(kept_dates) > 0:
        if int(positions.min()) < 20 + lookback - 1:
            raise AssertionError(
                f"seq64 warmup violation: min position {positions.min()} < {20 + lookback - 1}"
            )
        if not np.isfinite(windows).all():
            raise AssertionError("seq64 windows contain NaN/Inf.")
    return windows, positions, kept_dates


def prepare_all_data(repo_root: Path = ML_REPO_ROOT) -> PreparedData:
    """Load and validate all immutable datasets, features, targets, folds, and pre-2022 subfolds."""
    verified_hashes = verify_frozen_assets(repo_root)
    prices = load_clean_prices(repo_root, cutoff=HARD_CUTOFF_DATE)
    features = build_features(prices)
    targets = compute_targets(prices)
    volatilities = compute_causal_volatilities(features)

    usable_mask = np.isfinite(features[list(LIGHTGBM_FEATURES)]).all(axis=1) & targets["trade_ret"].notna()
    usable_dates = features.index[usable_mask]

    # Outer 4 folds match folds.csv (< 2025-10-10)
    prices_lt_cutoff = prices.loc[prices.index < HARD_CUTOFF_DATE]
    usable_lt_cutoff = usable_dates[usable_dates < HARD_CUTOFF_DATE]
    outer_folds = _build_fold_specs_from_boundaries(
        prices=prices_lt_cutoff,
        targets=targets.loc[prices_lt_cutoff.index],
        usable_dates=usable_lt_cutoff,
        boundaries=FOLD_BOUNDARIES,
        strict_end_lt=True,
    )

    # Pre-2022 3-subfold inner OOF splits (2019, 2020, 2021)
    pre2022_subfolds = _build_fold_specs_from_boundaries(
        prices=prices_lt_cutoff,
        targets=targets.loc[prices_lt_cutoff.index],
        usable_dates=usable_lt_cutoff,
        boundaries=PRE2022_BOUNDARIES,
        strict_end_lt=True,
    )

    val_slice = build_val_2024_2025_split(prices, targets, usable_dates)

    return PreparedData(
        prices=prices,
        features=features,
        targets=targets,
        volatilities=volatilities,
        usable_dates=usable_dates,
        outer_folds=outer_folds,
        pre2022_subfolds=pre2022_subfolds,
        val_2024_2025=val_slice,
        verified_hashes=verified_hashes,
    )
