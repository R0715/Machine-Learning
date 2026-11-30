"""Official-engine verification, interface alignment, and mechanistic interpretability for C's DDG-DA LightGBM.

Runs inside the main repository's `.venv` without modifying any of C's original archived files.
Outputs are written to `C_LightGBM_完整交付_20261129/enhanced/`.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_cache")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

PACKAGE_DIR = Path(__file__).resolve().parent.parent
REPO_DIR = PACKAGE_DIR.parent
ENHANCED_DIR = PACKAGE_DIR / "enhanced"
FIG_DIR = ENHANCED_DIR / "figures"

sys.path.insert(0, str(REPO_DIR))
sys.path.insert(0, str(REPO_DIR / "src"))
sys.path.insert(0, str(PACKAGE_DIR / "code"))

from strategy import CostAwareStrategy, StrategyConfig
from weighted_backtest import run_backtest

# Configure Chinese-capable matplotlib fonts on macOS / Linux / Windows
plt.rcParams["font.sans-serif"] = ["PingFang SC", "Hiragino Sans GB", "STHeiti", "Arial Unicode MS", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 160


# ---------------------------------------------------------------------------
# 1. Pure-Python LightGBM text-model parser (exact inference + feature importance)
# ---------------------------------------------------------------------------

def parse_lgbm_text_model(path: Path) -> list[dict]:
    """Parse LightGBM v4 text model into a list of tree dicts."""
    text = path.read_text(encoding="utf-8")
    trees = []
    current = None
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("Tree="):
            if current is not None:
                trees.append(current)
            current = {"tree_index": int(line.split("=", 1)[1])}
        elif current is not None and "=" in line:
            key, val = line.split("=", 1)
            if key in ("num_leaves", "is_linear"):
                current[key] = int(val)
            elif key in ("split_feature", "left_child", "right_child", "decision_type"):
                current[key] = [int(x) for x in val.split()] if val else []
            elif key in ("split_gain", "threshold", "leaf_value"):
                current[key] = [float(x) for x in val.split()] if val else []
            elif key == "shrinkage":
                current[key] = float(val)
    if current is not None:
        trees.append(current)
    return trees


def predict_lgbm_trees(trees: list[dict], x: np.ndarray) -> np.ndarray:
    """Exact pure-Python traversal for standard non-linear LightGBM regression trees."""
    n = x.shape[0]
    out = np.zeros(n, dtype=np.float64)
    for tree in trees:
        if tree.get("is_linear", 0):
            raise NotImplementedError("Linear leaf trees require native LightGBM.")
        if tree["num_leaves"] == 1:
            out += tree["leaf_value"][0]
            continue
        split_feature = tree["split_feature"]
        threshold = tree["threshold"]
        left_child = tree["left_child"]
        right_child = tree["right_child"]
        leaf_value = tree["leaf_value"]
        for i in range(n):
            node = 0
            while node >= 0:
                f = split_feature[node]
                if x[i, f] <= threshold[node]:
                    node = left_child[node]
                else:
                    node = right_child[node]
            out[i] += leaf_value[~node]
    return out


def predict_saved_pure_python(model_dir: Path, features: pd.DataFrame) -> np.ndarray:
    """Predict using all saved members under `model_dir` without requiring native lightgbm."""
    member_preds = []
    for recipe_path in sorted(model_dir.rglob("inference.json")):
        recipe = json.loads(recipe_path.read_text(encoding="utf-8"))
        cols = recipe["features"]
        x = ((features.loc[:, cols] - recipe["mean"]) / recipe["std"]).to_numpy(dtype=np.float64)
        parts = []
        for idx, col_idx in enumerate(recipe["columns_per_member"], start=1):
            trees = parse_lgbm_text_model(recipe_path.parent / f"member_{idx}.txt")
            assert len(trees) == recipe["rounds"][idx - 1]
            parts.append(predict_lgbm_trees(trees, x[:, col_idx]))
        member_preds.append(np.mean(parts, axis=0))
    return np.mean(member_preds, axis=0)


def extract_feature_importance(model_dir: Path) -> pd.DataFrame:
    """Aggregate normalized gain and split importance across all sub-models."""
    gain_totals = None
    split_totals = None
    feature_names = None
    model_count = 0
    for recipe_path in sorted(model_dir.rglob("inference.json")):
        recipe = json.loads(recipe_path.read_text(encoding="utf-8"))
        feature_names = recipe["features"]
        if gain_totals is None:
            gain_totals = np.zeros(len(feature_names), dtype=np.float64)
            split_totals = np.zeros(len(feature_names), dtype=np.float64)
        for idx, col_idx in enumerate(recipe["columns_per_member"], start=1):
            trees = parse_lgbm_text_model(recipe_path.parent / f"member_{idx}.txt")
            g = np.zeros(len(feature_names), dtype=np.float64)
            s = np.zeros(len(feature_names), dtype=np.float64)
            for tree in trees:
                for f_local, gain in zip(tree.get("split_feature", []), tree.get("split_gain", [])):
                    f_global = col_idx[f_local]
                    g[f_global] += gain
                    s[f_global] += 1.0
            gain_totals += g / max(g.sum(), 1e-12)
            split_totals += s / max(s.sum(), 1e-12)
            model_count += 1
    df = pd.DataFrame({
        "feature": feature_names,
        "gain_share": gain_totals / model_count,
        "split_share": split_totals / model_count,
    })
    return df.sort_values("gain_share", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------------------
# 2. Recompute DDG-DA state weights directly from C's exact formula (for interpretability)
# ---------------------------------------------------------------------------

def compute_ddg_state_weights(features: pd.DataFrame, train_dates: pd.DatetimeIndex, cutoff: str) -> tuple[pd.Series, dict]:
    """Replicate C's exact `state_weights` from `train_experiment.py` and return diagnostic stats."""
    state_cols = ["ret_20", "ret_vol_20", "volume_rel_20"]
    refit_days = 63
    past = features.loc[features.index < pd.Timestamp(cutoff), state_cols].dropna().copy()
    for name in ("ret_vol_20", "volume_rel_20"):
        offset = 0.0 if name == "ret_vol_20" else 1.0
        past[name] = np.log(np.maximum(past[name] + offset, 1e-5))
    mean = past.mean()
    scale = past.std(ddof=0).clip(lower=1e-8)
    z = ((past - mean) / scale).clip(-5, 5)
    values = z.to_numpy()
    count = len(values) // refit_days
    blocks = values[-count * refit_days:].reshape(count, refit_days, z.shape[1])
    summaries = np.c_[blocks.mean(axis=1), np.log(blocks.std(axis=1).clip(0.2, 5))]
    predictors = np.c_[summaries[1:], summaries[1:] - summaries[:-1]]
    x_reg = predictors[:-1]
    y_reg = summaries[2:]
    centered = x_reg - x_reg.mean(axis=0)
    slope = np.linalg.solve(centered.T @ centered + 12.0 * np.eye(x_reg.shape[1]), centered.T @ (y_reg - y_reg.mean(axis=0)))
    intercept = y_reg.mean(axis=0) - x_reg.mean(axis=0) @ slope
    predicted = intercept + predictors[-1] @ slope

    train_z = z.loc[train_dates].to_numpy()
    source_mean, source_std = train_z.mean(axis=0), train_z.std(axis=0).clip(0.2, 5)
    target_mean, target_log_std = np.split(predicted, 2)
    target_mean = target_mean.clip(-2.0, 2.0)
    target_std = np.exp(target_log_std.clip(np.log(0.30), np.log(3.0)))
    log_ratio = (
        np.log(source_std / target_std)
        + 0.5 * ((train_z - source_mean) / source_std) ** 2
        - 0.5 * ((train_z - target_mean) / target_std) ** 2
    ).sum(axis=1)
    raw_w = np.exp(np.clip(0.5 * log_ratio, np.log(0.25), np.log(4.0)))
    norm_w = raw_w / raw_w.mean()
    w_series = pd.Series(norm_w, index=train_dates, name="ddg_weight")
    diag = {
        "cutoff": cutoff,
        "state_cols": state_cols,
        "source_mean_z": source_mean.tolist(),
        "source_std_z": source_std.tolist(),
        "last_block_mean_z": summaries[-1, :3].tolist(),
        "predicted_target_mean_z": target_mean.tolist(),
        "predicted_target_std_z": target_std.tolist(),
        "effective_sample_size": float(norm_w.sum() ** 2 / (norm_w ** 2).sum()),
        "total_train_rows": int(len(norm_w)),
        "weight_min": float(norm_w.min()),
        "weight_max": float(norm_w.max()),
        "weight_p90_p10_ratio": float(np.percentile(norm_w, 90) / np.percentile(norm_w, 10)),
    }
    return w_series, diag


# ---------------------------------------------------------------------------
# 3. Signal quality metrics & official backtest runner
# ---------------------------------------------------------------------------

def signal_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    err = y_true - y_pred
    rmse = float(np.sqrt(np.mean(err ** 2)))
    zero_rmse = float(np.sqrt(np.mean(y_true ** 2)))
    mae = float(np.mean(np.abs(err)))
    ic = float(np.corrcoef(y_pred, y_true)[0, 1]) if y_pred.std() > 0 else 0.0
    rank_ic = float(spearmanr(y_pred, y_true).statistic) if y_pred.std() > 0 else 0.0
    da = float(np.mean(np.sign(y_pred) == np.sign(y_true)))
    pos, neg = y_true > 0, y_true < 0
    up_recall = float(np.mean(y_pred[pos] > 0)) if pos.any() else np.nan
    down_recall = float(np.mean(y_pred[neg] < 0)) if neg.any() else np.nan
    bal_da = float(0.5 * (up_recall + down_recall))
    return {
        "rmse": rmse,
        "zero_rmse": zero_rmse,
        "mae": mae,
        "pearson_ic": ic,
        "spearman_ic": rank_ic,
        "direction_accuracy": da,
        "balanced_da": bal_da,
        "up_recall": up_recall,
        "down_recall": down_recall,
        "pred_mean": float(y_pred.mean()),
        "pred_std": float(y_pred.std()),
        "pos_signal_rate": float(np.mean(y_pred > 0)),
    }


def run_official_suite(prices: pd.DataFrame, cfg: StrategyConfig):
    """Evaluate all 15 C finalists on the team's official weighted_backtest + CostAwareStrategy."""
    periods = [
        ("primary", PACKAGE_DIR / "results/primary_predictions.csv", "2024-10-11", "2025-10-10"),
        ("bearish_2022", PACKAGE_DIR / "results/2022_predictions.csv", "2022-01-04", "2022-12-30"),
        ("test", PACKAGE_DIR / "results/test_predictions.csv", "2025-10-10", "2026-10-23"),
    ]
    rows = []
    curves = {}
    decisions_store = {}
    for period_name, csv_path, start, end in periods:
        df = pd.read_csv(csv_path, parse_dates=["date"], encoding="utf-8-sig")
        # Buy & Hold under exact same official engine
        first_cand = df["candidate"].iloc[0]
        ref_dates = df[df["candidate"] == first_cand].set_index("date").sort_index().index
        bh_pred = pd.Series(0.0, index=ref_dates)
        bh_m, bh_daily, _ = run_backtest(prices, bh_pred, start, end, lambda h, p, a: 1.0)
        curves[(period_name, "buy_hold")] = bh_daily
        rows.append({
            "period": period_name,
            "candidate": "buy_hold",
            "total_return": bh_m["total_return"],
            "annual_return": bh_m["annual_return"],
            "max_drawdown": bh_m["max_drawdown"],
            "sharpe": bh_m["sharpe"],
            "calmar": bh_m["calmar"],
            "trade_count": bh_m["trade_count"],
            "total_fees": bh_m["total_fees"],
            "avg_weight": float(bh_daily["current_weight"].mean()),
            "stop_days": 0,
        })
        for cand, grp in df.groupby("candidate", sort=False):
            sub = grp.set_index("date").sort_index()
            pred_s = sub["prediction"]
            policy = CostAwareStrategy(config=cfg)
            m, daily, fills = run_backtest(prices, pred_s, start, end, policy)
            dec_df = pd.DataFrame(policy.decisions)
            stop_days = int(dec_df["reason"].isin(["drawdown_stop", "cooldown"]).sum())
            sig = signal_metrics(sub["target"].to_numpy(), pred_s.to_numpy())
            rows.append({
                "period": period_name,
                "candidate": cand,
                "total_return": m["total_return"],
                "annual_return": m["annual_return"],
                "max_drawdown": m["max_drawdown"],
                "sharpe": m["sharpe"],
                "calmar": m["calmar"],
                "trade_count": m["trade_count"],
                "total_fees": m["total_fees"],
                "avg_weight": float(daily["current_weight"].mean()),
                "stop_days": stop_days,
                **sig,
            })
            if cand in ("plain/child40x3", "plain/child50x5", "ddg/child60x3+child80x3", "ddg_pl/child80x5"):
                curves[(period_name, cand)] = daily
                decisions_store[(period_name, cand)] = dec_df
    return pd.DataFrame(rows), curves, decisions_store


# ---------------------------------------------------------------------------
# 4. Export 251-row × 10-column interface-aligned prediction file
# ---------------------------------------------------------------------------

def export_interface_aligned_predictions(features: pd.DataFrame, official_b_lgbm_path: Path) -> pd.DataFrame:
    """Verify pure-Python inference matches C's 250 test predictions, then export 251-row official schema."""
    ref_df = pd.read_csv(PACKAGE_DIR / "results/test_predictions.csv", parse_dates=["date"], encoding="utf-8-sig")
    ddg_ref = ref_df[ref_df["candidate"] == "ddg/child60x3+child80x3"].set_index("date").sort_index()

    b_df = pd.read_csv(official_b_lgbm_path, encoding="utf-8-sig")
    b_dates = pd.to_datetime(b_df["date"])
    assert len(b_df) == 251, f"Expected 251 rows in B template, got {len(b_df)}"

    feat_251 = features.loc[b_dates]
    preds_251 = predict_saved_pure_python(PACKAGE_DIR / "models/ddg", feat_251)
    pred_series = pd.Series(preds_251, index=b_dates)

    # Exact verification on all 250 reference dates
    max_diff = float(np.max(np.abs(pred_series.loc[ddg_ref.index].to_numpy() - ddg_ref["prediction"].to_numpy())))
    assert max_diff < 1e-12, f"Pure-Python inference mismatch: max_diff={max_diff}"
    print(f"[Verified] Pure-Python tree inference matches C's 250 DDG-DA predictions (max abs diff = {max_diff:.2e})")

    aligned = b_df.copy()
    aligned["model_id"] = "C_ddg_lightgbm_child60x3_child80x3_20261129"
    aligned["pred_trade_ret"] = preds_251
    out_path = ENHANCED_DIR / "c_ddg_lightgbm_predictions_251rows.csv"
    aligned.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"[Exported] {out_path} ({len(aligned)} rows × {aligned.shape[1]} cols)")
    return aligned


# ---------------------------------------------------------------------------
# 5. Visualization suite (4 interpretability & logic-chain figures)
# ---------------------------------------------------------------------------

def plot_official_curves(curves: dict):
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.2), gridspec_kw={"height_ratios": [2.2, 1.1]})
    styles = [
        ("ddg/child60x3+child80x3", "C 选中: DDG-DA LightGBM", "#D62728", 2.2, "-"),
        ("ddg_pl/child80x5", "DDG-DA + 线性叶子 (PL)", "#FF7F0E", 1.5, "--"),
        ("plain/child50x5", "普通 LightGBM (child50×5)", "#1F77B4", 1.7, "-"),
        ("plain/child40x3", "普通 LightGBM (child40×3)", "#2CA02C", 1.4, ":"),
        ("buy_hold", "买入持有 (创业板指)", "#7F7F7F", 1.5, "-."),
    ]
    panels = [
        ("bearish_2022", "2022 熊市裁决期（官方回测引擎，买入持有 -27.8%）", 0),
        ("test", "2025-10 至 2026-10 正式测试期（官方回测引擎，买入持有 -9.8%）", 1),
    ]
    for period_key, title, col in panels:
        ax_nav = axes[0, col]
        ax_dd = axes[1, col]
        for key, label, color, lw, ls in styles:
            daily = curves[(period_key, key)]
            ret_pct = (daily["nav"].iloc[-1] - 1.0) * 100
            mdd_pct = -daily["drawdown"].min() * 100
            ax_nav.plot(daily.index, daily["nav"], label=f"{label} ({ret_pct:+.1f}%)", color=color, lw=lw, ls=ls)
            ax_dd.plot(daily.index, daily["drawdown"] * 100, label=f"MDD {mdd_pct:.1f}%", color=color, lw=lw * 0.85, ls=ls)
        ax_nav.axhline(1.0, color="#999999", lw=0.8, ls=":")
        ax_nav.set_title(title, fontsize=11.5, fontweight="bold")
        ax_nav.set_ylabel("净值 (初始=1.0)")
        ax_nav.grid(alpha=0.25)
        ax_nav.legend(loc="best", fontsize=8.5, frameon=True, framealpha=0.9)
        ax_dd.axhline(-10.0, color="#D62728", lw=0.9, ls="--", alpha=0.6, label="10% 止损线")
        ax_dd.set_ylabel("回撤 (%)")
        ax_dd.grid(alpha=0.25)
        ax_dd.tick_params(axis="x", rotation=20)
        ax_nav.tick_params(axis="x", labelbottom=False)
    fig.suptitle("官方回测引擎（CostAwareStrategy + A股税费）净值与回撤对比", fontsize=13.5, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(FIG_DIR / "01_official_backtest_curves.png", dpi=180)
    plt.close(fig)


def plot_ddg_weight_mechanism(features: pd.DataFrame, w_2022: pd.Series, w_test: pd.Series, diag_2022: dict, diag_test: dict):
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))

    # Left: Yearly average DDG-DA weight for 2022 training vs Test training
    ax = axes[0]
    y_test = w_test.groupby(w_test.index.year).mean()
    y_2022 = w_2022.groupby(w_2022.index.year).mean().reindex(y_test.index)
    x = np.arange(len(y_test))
    width = 0.38
    ax.bar(x - width / 2, y_2022.values, width=width, label="2022 熊市裁决期训练权重", color="#1F77B4", alpha=0.85)
    ax.bar(x + width / 2, y_test.values, width=width, label="2025-10 测试期训练权重", color="#D62728", alpha=0.85)
    ax.axhline(1.0, color="#444444", ls="--", lw=1.0, label="均匀权重基线 (1.0)")
    ax.set_xticks(x)
    ax.set_xticklabels([str(yr) for yr in y_test.index], rotation=45, fontsize=8.5)
    ax.set_ylabel("年度平均样本权重")
    ax.set_title("DDG-DA 状态预测加权：各历史年份获得的训练权重", fontsize=11, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8.5)

    # Right: Weight distribution across volatility & return regimes (for Test training)
    ax2 = axes[1]
    sub = features.loc[w_test.index, ["ret_20", "ret_vol_20", "volume_rel_20"]].copy()
    sub["weight"] = w_test.values
    sub["vol_bin"] = pd.qcut(sub["ret_vol_20"], 4, labels=["极低波动\nQ1", "中低波动\nQ2", "中高波动\nQ3", "高波动\nQ4"])
    sub["ret_bin"] = pd.qcut(sub["ret_20"], 3, labels=["弱势/下跌", "震荡", "强势/上涨"])
    pivot = sub.pivot_table(index="vol_bin", columns="ret_bin", values="weight", aggfunc="mean", observed=False)
    im = ax2.imshow(pivot.values, cmap="RdYlBu_r", vmin=0.5, vmax=1.6, aspect="auto")
    ax2.set_xticks(range(len(pivot.columns)))
    ax2.set_xticklabels(pivot.columns, fontsize=9.5)
    ax2.set_yticks(range(len(pivot.index)))
    ax2.set_yticklabels(pivot.index, fontsize=9.5)
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            val = pivot.values[i, j]
            ax2.text(j, i, f"{val:.2f}x", ha="center", va="center",
                     color="white" if val > 1.3 or val < 0.65 else "black", fontweight="bold", fontsize=10)
    cbar = fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
    cbar.set_label("平均样本权重倍数")
    ax2.set_title(
        f"测试期 DDG-DA 权重按市场状态分布 (有效样本量 {diag_test['effective_sample_size']:.0f}/{diag_test['total_train_rows']})",
        fontsize=10.5, fontweight="bold",
    )

    fig.suptitle("DDG-DA 可解释性（一）：历史样本重加权机制", fontsize=13, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(FIG_DIR / "02_ddg_weight_regime_mechanism.png", dpi=180)
    plt.close(fig)


def plot_feature_importance_shift(imp_ddg: pd.DataFrame, imp_plain: pd.DataFrame):
    merged = imp_ddg.merge(imp_plain, on="feature", suffixes=("_ddg", "_plain"))
    merged["gain_diff"] = merged["gain_share_ddg"] - merged["gain_share_plain"]
    merged = merged.sort_values("gain_share_ddg", ascending=True)

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 6.0), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Left: Gain share comparison
    ax = axes[0]
    y = np.arange(len(merged))
    h = 0.38
    ax.barh(y + h / 2, merged["gain_share_ddg"] * 100, height=h, color="#D62728", alpha=0.88, label="DDG-DA LightGBM (6模型均值)")
    ax.barh(y - h / 2, merged["gain_share_plain"] * 100, height=h, color="#1F77B4", alpha=0.80, label="普通 LightGBM child50×5")
    ax.set_yticks(y)
    ax.set_yticklabels(merged["feature"], fontsize=9)
    ax.set_xlabel("归一化分裂增益占比 (%)")
    ax.set_title("16 个特征的分裂增益重要性对比", fontsize=11, fontweight="bold")
    ax.grid(axis="x", alpha=0.25)
    ax.legend(loc="lower right", fontsize=9)

    # Right: Shift (DDG - Plain)
    ax2 = axes[1]
    colors = ["#D62728" if v >= 0 else "#1F77B4" for v in merged["gain_diff"]]
    ax2.barh(y, merged["gain_diff"] * 100, color=colors, alpha=0.85)
    ax2.axvline(0.0, color="#333333", lw=1.0)
    ax2.set_yticks(y)
    ax2.set_yticklabels([])
    ax2.set_xlim(-5.4, 5.0)
    ax2.set_xlabel("增益占比变化: DDG-DA − 普通 (百分点)")
    ax2.set_title("状态预测加权带来的特征注意力迁移", fontsize=11, fontweight="bold")
    ax2.grid(axis="x", alpha=0.25)
    for idx_i, val in enumerate(merged["gain_diff"] * 100):
        offset = 0.08 if val >= 0 else -0.08
        ax2.text(val + offset, idx_i, f"{val:+.2f}pp", va="center", ha="left" if val >= 0 else "right", fontsize=8)

    fig.suptitle("DDG-DA 可解释性（二）：样本加权如何重塑树模型的特征依赖", fontsize=13, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(FIG_DIR / "03_feature_importance_shift.png", dpi=180)
    plt.close(fig)


def plot_signal_and_exposure(official_df: pd.DataFrame, curves: dict, prices: pd.DataFrame):
    test_df = official_df[official_df["period"] == "test"].set_index("candidate")
    models = ["plain/child40x3", "plain/child50x5", "ddg/child60x3+child80x3", "ddg_pl/child80x5"]
    labels = ["Plain\nchild40×3", "Plain\nchild50×5", "DDG-DA\n(选中)", "DDG-DA\n+PL"]

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.3), gridspec_kw={"width_ratios": [1.0, 1.35]})

    # Left: Directional accuracy & Down-day recall vs RMSE decoupling
    ax = axes[0]
    x = np.arange(len(models))
    w = 0.26
    da = [test_df.loc[m, "direction_accuracy"] * 100 for m in models]
    bda = [test_df.loc[m, "balanced_da"] * 100 for m in models]
    down_rec = [test_df.loc[m, "down_recall"] * 100 for m in models]
    ax.bar(x - w, da, width=w, label="方向准确率 (DA)", color="#2CA02C", alpha=0.85)
    ax.bar(x, bda, width=w, label="平衡方向准确率 (BalDA)", color="#D62728", alpha=0.88)
    ax.bar(x + w, down_rec, width=w, label="下跌日识别率 (空头召回)", color="#1F77B4", alpha=0.85)
    ax.axhline(50.0, color="#666666", ls="--", lw=0.9)
    for i in range(len(models)):
        ax.text(x[i], bda[i] + 0.6, f"{bda[i]:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#D62728")
        ax.text(x[i] + w, down_rec[i] + 0.6, f"{down_rec[i]:.1f}%", ha="center", va="bottom", fontsize=8, color="#1F77B4")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(35, 64)
    ax.set_ylabel("百分比 (%)")
    ax.set_title("为何 RMSE 相近却收益翻倍：方向精度与避跌能力", fontsize=10.8, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper left", fontsize=8.3)

    # Right: Rolling 20-day average exposure vs ChiNext Index close during Test period
    ax2 = axes[1]
    ddg_daily = curves[("test", "ddg/child60x3+child80x3")]
    plain_daily = curves[("test", "plain/child50x5")]
    idx_close = prices.loc[ddg_daily.index, "close"]
    ax2.plot(ddg_daily.index, ddg_daily["current_weight"].rolling(10, min_periods=1).mean() * 100,
             color="#D62728", lw=2.0, label="DDG-DA 10日均仓位 (%)")
    ax2.plot(plain_daily.index, plain_daily["current_weight"].rolling(10, min_periods=1).mean() * 100,
             color="#1F77B4", lw=1.5, ls="--", alpha=0.85, label="Plain child50×5 10日均仓位 (%)")
    ax2.set_ylabel("仓位暴露 (%)")
    ax2.set_ylim(-5, 105)
    ax2.grid(alpha=0.25)
    ax2.tick_params(axis="x", rotation=20)
    ax2_r = ax2.twinx()
    ax2_r.plot(idx_close.index, idx_close.values, color="#555555", lw=1.3, alpha=0.55, label="创业板指收盘价 (右轴)")
    ax2_r.set_ylabel("创业板指点位", color="#555555")
    ax2.set_title("测试期（下跌市）动态仓位与指数走势对比", fontsize=10.8, fontweight="bold")
    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2_r.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=8.2, frameon=True, framealpha=0.9)

    fig.suptitle("DDG-DA 可解释性（三）：信号质量与熊市风控仓位行为", fontsize=13, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(FIG_DIR / "04_signal_quality_and_exposure.png", dpi=180)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 6. Main driver
# ---------------------------------------------------------------------------

def main():
    ENHANCED_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    prices = pd.read_csv(REPO_DIR / "data/clean_prices.csv", index_col="date", parse_dates=["date"], encoding="utf-8-sig")
    features = pd.read_csv(PACKAGE_DIR / "data/stage2/history/features_history.csv", index_col="date", parse_dates=["date"], encoding="utf-8-sig")
    cfg_data = json.loads((REPO_DIR / "config/strategy_frozen.json").read_text(encoding="utf-8"))["config"]
    cfg = StrategyConfig(**cfg_data)

    # 1. Official backtest suite
    official_df, curves, _ = run_official_suite(prices, cfg)
    official_df.to_csv(ENHANCED_DIR / "official_backtest_all_finalists.csv", index=False, encoding="utf-8-sig")
    print(f"[Saved] {ENHANCED_DIR / 'official_backtest_all_finalists.csv'} ({len(official_df)} rows)")

    # 2. Interface-aligned 251-row prediction export
    export_interface_aligned_predictions(features, REPO_DIR / "outputs/preds/lightgbm_predictions.csv")

    # 3. Feature importance comparison
    imp_ddg = extract_feature_importance(PACKAGE_DIR / "models/ddg")
    imp_plain = extract_feature_importance(PACKAGE_DIR / "models/plain_child50x5")
    imp_merged = imp_ddg.merge(imp_plain, on="feature", suffixes=("_ddg", "_plain"))
    imp_merged["gain_diff"] = imp_merged["gain_share_ddg"] - imp_merged["gain_share_plain"]
    imp_merged.to_csv(ENHANCED_DIR / "feature_importance_comparison.csv", index=False, encoding="utf-8-sig")
    print(f"[Saved] {ENHANCED_DIR / 'feature_importance_comparison.csv'}")

    # 4. DDG-DA sample weights diagnostic
    supplied = pd.concat([
        pd.read_csv(PACKAGE_DIR / "data/stage2/train/y_trade.csv", index_col="date", parse_dates=["date"], encoding="utf-8-sig"),
        pd.read_csv(PACKAGE_DIR / "data/stage2/val/y_trade.csv", index_col="date", parse_dates=["date"], encoding="utf-8-sig"),
    ]).sort_index()
    first_aligned = supplied.index[63]
    d = prices.index.to_series()
    label_end = d.shift(-2)
    valid_idx = supplied.index[supplied.index >= first_aligned]
    train_2022_idx = valid_idx[(valid_idx < "2022-01-01") & (label_end.loc[valid_idx] < "2022-01-01")]
    train_test_idx = valid_idx[(valid_idx < "2025-10-10") & (label_end.loc[valid_idx] < "2025-10-10")]
    w_2022, diag_2022 = compute_ddg_state_weights(features, train_2022_idx, "2022-01-01")
    w_test, diag_test = compute_ddg_state_weights(features, train_test_idx, "2025-10-10")
    (ENHANCED_DIR / "ddg_weight_diagnostics.json").write_text(
        json.dumps({"bearish_2022": diag_2022, "test_2025_2026": diag_test}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"[Saved] {ENHANCED_DIR / 'ddg_weight_diagnostics.json'}")

    # 5. Generate 4 interpretability charts
    plot_official_curves(curves)
    plot_ddg_weight_mechanism(features, w_2022, w_test, diag_2022, diag_test)
    plot_feature_importance_shift(imp_ddg, imp_plain)
    plot_signal_and_exposure(official_df, curves, prices)
    print(f"[Saved] 4 interpretability figures in {FIG_DIR}")

    # Print key summary for report drafting
    print("\n--- Top 6 Features (DDG-DA Gain Share) ---")
    print(imp_merged[["feature", "gain_share_ddg", "gain_share_plain", "gain_diff"]].head(6).to_string(index=False))
    print("\n--- Biggest Positive/Negative Feature Shifts ---")
    print(imp_merged.sort_values("gain_diff", ascending=False)[["feature", "gain_share_ddg", "gain_share_plain", "gain_diff"]].head(4).to_string(index=False))
    print(imp_merged.sort_values("gain_diff", ascending=True)[["feature", "gain_share_ddg", "gain_share_plain", "gain_diff"]].head(4).to_string(index=False))
    print("\n--- Official Test Summary (Key Models) ---")
    key_cands = ["buy_hold", "plain/child40x3", "plain/child50x5", "ddg/child60x3+child80x3", "ddg_pl/child80x5", "ddg_de/child80x3", "ddg_pl_de/child80x3"]
    sub_test = official_df[(official_df["period"] == "test") & (official_df["candidate"].isin(key_cands))]
    print(sub_test[["candidate", "total_return", "annual_return", "max_drawdown", "sharpe", "avg_weight", "stop_days", "direction_accuracy", "balanced_da", "down_recall"]].to_string(index=False))


if __name__ == "__main__":
    main()
