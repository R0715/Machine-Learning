"""ChiNext 399006 D-group leak-free ablation and verification package."""

import os
from pathlib import Path
import sys

# Ensure torch is imported before lightgbm to avoid macOS dual-libomp runtime collision.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import torch  # noqa: F401,E402


def resolve_repo_root() -> Path:
    """Resolve upstream repository root via ML_REPO_ROOT env var or ancestor scan."""
    env = os.environ.get("ML_REPO_ROOT")
    if env:
        return Path(env).resolve()
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "config" / "strategy_frozen.json").is_file() and (parent / "src" / "weighted_backtest.py").is_file():
            return parent
    return Path("/tmp/Machine-Learning")


D_GROUP_ROOT = Path(__file__).resolve().parent.parent
ML_REPO_ROOT = resolve_repo_root()
for _p in (ML_REPO_ROOT, D_GROUP_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

__all__ = ["D_GROUP_ROOT", "ML_REPO_ROOT", "resolve_repo_root"]
