"""Strict anti-leakage boundary checks, frozen SHA-256 verification, and purge/embargo assertions."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

HARD_CUTOFF_DATE = pd.Timestamp("2025-10-10")
HARD_CUTOFF_STR = "2025-10-10"

EXPECTED_FROZEN_SHA256 = {
    "config/strategy_frozen.json": "e75c757284877ab0a52a4a6e6147915a515f7fed43cd75f863fc4337dab7ca23",
    "dataset/revised/manifest.json": "479bea62b162afe491cdfaa9e6bcb2ffc03759ec593db22b275ad02bd8774f5c",
    "dataset/revised/preprocessing.json": "00e88089ea82ab890234b36b48043e98c370e5b603d82d93a936edb9142e8984",
    "data/clean_prices.csv": "894531cd85d98f18d01b81a4beb85ddda2a10d0d854123bdb4b46151a23fafe7",
}

FORBIDDEN_SUBSTRINGS = (
    "dataset/revised/test",
    "outputs/preds",
    "archive_replay_check.csv",
    "test_metrics.csv",
    "strategy_metrics.csv",
)


def compute_file_sha256(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def verify_frozen_assets(repo_root: Path | None = None) -> dict[str, str]:
    """Verify SHA-256 hashes of all immutable upstream configuration and data files."""
    if repo_root is None:
        from d_group_experiments import ML_REPO_ROOT

        repo_root = ML_REPO_ROOT
    verified: dict[str, str] = {}
    for rel_path, expected in EXPECTED_FROZEN_SHA256.items():
        full_path = repo_root / rel_path
        if not full_path.exists():
            raise FileNotFoundError(f"Frozen asset missing: {full_path}")
        actual = compute_file_sha256(full_path)
        if actual != expected:
            raise AssertionError(
                f"SHA-256 mismatch for {full_path}: expected {expected}, got {actual}"
            )
        verified[rel_path] = actual
    return verified


def assert_max_date_cutoff(
    dates: pd.DatetimeIndex | pd.Series | Iterable,
    cutoff: pd.Timestamp = HARD_CUTOFF_DATE,
    label: str = "data",
    require_monotonic: bool = True,
) -> None:
    """Ensure all dates are valid, finite, and strictly <= HARD_CUTOFF_DATE (2025-10-10)."""
    idx = pd.DatetimeIndex(pd.to_datetime(dates))
    if idx.empty:
        raise AssertionError(f"{label} dates cannot be empty.")
    if idx.hasnans:
        raise AssertionError(f"{label} contains NaT dates.")
    if require_monotonic:
        if not idx.is_unique or not idx.is_monotonic_increasing:
            raise AssertionError(f"{label} dates must be unique and strictly increasing.")
    if idx.max() > cutoff:
        raise AssertionError(
            f"LEAKAGE DETECTED in {label}: max date {idx.max().date()} > cutoff {cutoff.date()}"
        )


def assert_purged_split(
    train_dates: pd.DatetimeIndex,
    train_return_end_dates: pd.Series,
    eval_first_date: pd.Timestamp,
    min_purge_days: int = 2,
    embargo_days: int = 0,
    trading_calendar: pd.DatetimeIndex | None = None,
    label: str = "split",
) -> None:
    """Assert zero label overlap and required purge+embargo gap before eval_first_date."""
    assert_max_date_cutoff(train_dates, label=f"{label}.train_dates")
    eval_first_date = pd.Timestamp(eval_first_date)
    if eval_first_date > HARD_CUTOFF_DATE:
        raise AssertionError(f"LEAKAGE DETECTED: {label} eval_first_date > {HARD_CUTOFF_STR}")

    aligned_end = pd.to_datetime(train_return_end_dates.loc[train_dates])
    if aligned_end.isna().any():
        raise AssertionError(f"{label}: train_return_end_dates contains NaT.")
    if aligned_end.max() >= eval_first_date:
        raise AssertionError(
            f"LEAKAGE DETECTED in {label}: max(train.return_end_date)="
            f"{aligned_end.max().date()} >= eval_first_date={eval_first_date.date()}"
        )
    if train_dates.max() >= eval_first_date:
        raise AssertionError(
            f"LEAKAGE DETECTED in {label}: max(train_date)={train_dates.max().date()} >= {eval_first_date.date()}"
        )
    if trading_calendar is not None:
        eval_pos = int(trading_calendar.get_loc(eval_first_date))
        train_last_pos = int(trading_calendar.get_loc(train_dates[-1]))
        min_pos_gap = 1 + min_purge_days + embargo_days
        actual_gap = eval_pos - train_last_pos
        if actual_gap < min_pos_gap:
            raise AssertionError(
                f"INSUFFICIENT PURGE/EMBARGO in {label}: idx(eval_first) - idx(train_last) = "
                f"{actual_gap} < {min_pos_gap} (skipped={actual_gap - 1}, required>={min_pos_gap - 1})"
            )


def assert_no_forbidden_paths(paths: Iterable[str | Path]) -> None:
    """Guard against referencing any test-set or post-cutoff files."""
    for p in paths:
        s = str(p).replace("\\", "/")
        for bad in FORBIDDEN_SUBSTRINGS:
            if bad in s:
                raise AssertionError(f"Forbidden anti-leakage path referenced: {s}")
