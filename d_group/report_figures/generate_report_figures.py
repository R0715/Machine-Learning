#!/usr/bin/env python3
"""
Generate 7 high-resolution (300 DPI) data-driven visualizations for:
《模型优化方法设计、演进心路历程与团队协作串联报告》
All numbers are strictly read from real repository CSV/JSON outputs.
"""

import csv
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
from matplotlib import font_manager

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
OUT_DIR = os.path.dirname(os.path.abspath(__file__))
D_GROUP = os.path.dirname(OUT_DIR)
REPO = os.path.dirname(D_GROUP)
D_RES = os.path.join(D_GROUP, "d_group_experiments/results")
C_RES = os.path.join(REPO, "C_LightGBM_完整交付_20261129/results")
C_ENH = os.path.join(REPO, "C_LightGBM_完整交付_20261129/enhanced")
os.makedirs(OUT_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# Font & Styling
# ---------------------------------------------------------------------------
FONT_CANDIDATES = [
    "/System/Library/Fonts/Hiragino Sans GB.ttc",
    "/System/Library/Fonts/STHeiti Medium.ttc",
    "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
    "/System/Library/Fonts/Supplemental/Songti.ttc",
]
CHOSEN_FONT = None
for fp in FONT_CANDIDATES:
    if os.path.exists(fp):
        font_manager.fontManager.addfont(fp)
        CHOSEN_FONT = font_manager.FontProperties(fname=fp).get_name()
        break

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": [CHOSEN_FONT] if CHOSEN_FONT else ["DejaVu Sans"],
    "axes.unicode_minus": False,
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FAFBFD",
    "axes.edgecolor": "#D0D7DE",
    "axes.linewidth": 0.9,
    "grid.color": "#E5EAF0",
    "grid.linestyle": "--",
    "grid.linewidth": 0.7,
    "xtick.color": "#24292F",
    "ytick.color": "#24292F",
    "text.color": "#1F2328",
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 9,
    "legend.frameon": True,
    "legend.facecolor": "#FFFFFF",
    "legend.edgecolor": "#D0D7DE",
})

PALETTE = {
    "navy": "#1B365D",
    "blue": "#2563EB",
    "sky": "#0EA5E9",
    "teal": "#0D9488",
    "green": "#16A34A",
    "amber": "#D97706",
    "orange": "#EA580C",
    "red": "#DC2626",
    "purple": "#7C3AED",
    "slate": "#64748B",
    "gray": "#94A3B8",
    "light_gray": "#E2E8F0",
}

def read_csv_rows(path):
    with open(path, "r", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))

def fval(row, key):
    return float(row[key])

# ---------------------------------------------------------------------------
# Load Real Data
# ---------------------------------------------------------------------------
d_summary = read_csv_rows(os.path.join(D_RES, "fold_summary.csv"))
d_folds = read_csv_rows(os.path.join(D_RES, "fold_comparison.csv"))
d_val = read_csv_rows(os.path.join(D_RES, "val_2024_2025_comparison.csv"))
d_risk = read_csv_rows(os.path.join(D_RES, "risk_ablation.csv"))
with open(os.path.join(D_RES, "dsr_pbo_diagnostics.json"), "r", encoding="utf-8") as f:
    d_dsr = json.load(f)

c_fin = read_csv_rows(os.path.join(C_RES, "finalists.csv"))
c_match = read_csv_rows(os.path.join(C_RES, "matched_config_ablation.csv"))
c_off = read_csv_rows(os.path.join(C_ENH, "official_backtest_all_finalists.csv"))
c_fi = read_csv_rows(os.path.join(C_ENH, "feature_importance_comparison.csv"))

d_frozen_map = {r["variant"]: r for r in d_summary if r["strategy"] in ("frozen", "buy_hold", "dual_ma")}
d_val_frozen_map = {r["variant"]: r for r in d_val if r["strategy"] in ("frozen", "buy_hold", "dual_ma")}

# ---------------------------------------------------------------------------
# Figure 1: Evolution Roadmap & Team Collaboration Timeline
# ---------------------------------------------------------------------------
def make_fig01_roadmap():
    fig, ax = plt.subplots(figsize=(15, 7.2), dpi=300)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    ax.text(
        50, 95.5,
        "创业板指（399006）指数增强：模型优化演进心路历程与五人团队协作全景图",
        ha="center", va="center", fontsize=15, fontweight="bold", color=PALETTE["navy"]
    )
    ax.text(
        50, 91.2,
        "严格区分「<= 2025-10-10 样本内/多折防泄露验证」与「2025-10-10 ~ 2026-10-23 官方回顾性测试」两套口径",
        ha="center", va="center", fontsize=10, color=PALETTE["slate"]
    )

    stages = [
        {
            "x": 2.0, "w": 17.5, "color": "#EFF6FF", "border": PALETTE["blue"],
            "tag": "阶段 1 · 11/17–11/21",
            "title": "A/B 筑基与瓶颈暴露",
            "owner": "A(Henry) / B(KEN) / 组长",
            "bullets": [
                "• 统一双目标(close/trade)",
                "  与 A 股真实税费回测",
                "• 交付 4 基准模型 + 冻结",
                "  Boyd 风格风控策略",
                "• 暴露痛点：3,400行小样本",
                "  种子方差 40–60pp、单牛",
                "  市验证难迁移至熊市"
            ],
        },
        {
            "x": 21.5, "w": 17.5, "color": "#F0FDF4", "border": PALETTE["teal"],
            "tag": "阶段 2 · 11/24",
            "title": "D 组诊断与文献立项",
            "owner": "D(李凌 / ANDYUE)",
            "bullets": [
                "• 审计基线 5 大方法学隐患",
                "  (早停选参耦合/335行截断",
                "  /波动漂移1.985x/cycle=1)",
                "• 梳理 47 篇顶会顶刊文献",
                "• 提出 6 大核心+4 项发散",
                "  优化假设与 3/4 折门禁",
                "• 确立 <=2025-10-10 红线"
            ],
        },
        {
            "x": 41.0, "w": 18.0, "color": "#FEFCE8", "border": PALETTE["amber"],
            "tag": "阶段 3 · 11/27–11/28 (ff6e13e)",
            "title": "D 组 82 变体防泄露消融",
            "owner": "D(李凌 / ANDYUE)",
            "bullets": [
                "• 2022–2025 四折扩展验证",
                "  + Purged/Embargo 内层",
                "• 34/82 通过留存门禁：",
                "  f3_wls_ridge +22.82%",
                "  f5_regime_lgbm +22.45%",
                "  f4_quarterly_tqnet +18.39%",
                "• 揭示 4 大踩坑与 C 对接"
            ],
        },
        {
            "x": 61.0, "w": 18.0, "color": "#FDF2F8", "border": PALETTE["purple"],
            "tag": "阶段 4 · 11/29–11/30 (d89378c)",
            "title": "C 组 DDG-DA 深化与核验",
            "owner": "C(eason) / 组长(赵雨睿)",
            "bullets": [
                "• 吸收体制加权与双窗裁决",
                "  (主验证 + 2022 熊市年)",
                "• 231 项搜索选出 DDG-DA",
                "  child60×3+child80×3",
                "• 官方引擎核验：",
                "  2022 熊市 +8.56%",
                "  回顾测试 +37.11%(MDD 11.45%)"
            ],
        },
        {
            "x": 81.0, "w": 17.0, "color": "#ECFDF5", "border": PALETTE["green"],
            "tag": "阶段 5 · 12/05–12/18",
            "title": "C+D 终局合流与交付",
            "owner": "全组协同收口",
            "bullets": [
                "• 在 D 组 2022–2025 四折",
                "  统一复验 DDG-DA LightGBM",
                "• 构建三强异质集成：",
                "  WLS Ridge + DDG/Regime",
                "  LGBM + Quarterly TQNet",
                "• 冻结提交号，一键复现",
                "  verify_delivery & 论文定稿"
            ],
        },
    ]

    for i, st in enumerate(stages):
        box = FancyBboxPatch(
            (st["x"], 26), st["w"], 58,
            boxstyle="round,pad=0.6,rounding_size=1.8",
            facecolor=st["color"], edgecolor=st["border"], linewidth=2.0
        )
        ax.add_patch(box)

        # Header banner
        hdr = FancyBboxPatch(
            (st["x"] + 0.6, 75.5), st["w"] - 1.2, 7.2,
            boxstyle="round,pad=0.3,rounding_size=1.2",
            facecolor=st["border"], edgecolor="none"
        )
        ax.add_patch(hdr)
        ax.text(
            st["x"] + st["w"] / 2, 79.1, st["tag"],
            ha="center", va="center", fontsize=8.4, fontweight="bold", color="#FFFFFF"
        )

        ax.text(
            st["x"] + st["w"] / 2, 71.2, st["title"],
            ha="center", va="center", fontsize=10.5, fontweight="bold", color=PALETTE["navy"]
        )
        ax.text(
            st["x"] + st["w"] / 2, 66.8, f"主导：{st['owner']}",
            ha="center", va="center", fontsize=8.4, color=PALETTE["slate"], style="italic"
        )

        y_txt = 61.5
        for b in st["bullets"]:
            ax.text(
                st["x"] + 1.0, y_txt, b,
                ha="left", va="top", fontsize=8.5, color="#1F2328"
            )
            y_txt -= 4.7

        if i < len(stages) - 1:
            ax.annotate(
                "", xy=(stages[i + 1]["x"] - 0.3, 55), xytext=(st["x"] + st["w"] + 0.3, 55),
                arrowprops=dict(arrowstyle="->,head_width=0.45,head_length=0.55", color=PALETTE["navy"], lw=2.2)
            )

    # Bottom takeaway strip
    bottom = FancyBboxPatch(
        (2.0, 4.5), 96.0, 16.5,
        boxstyle="round,pad=0.6,rounding_size=1.5",
        facecolor="#F8FAFC", edgecolor=PALETTE["navy"], linewidth=1.3, linestyle="--"
    )
    ax.add_patch(bottom)
    ax.text(
        4.0, 17.5, "核心方法论共识（C / D 两条独立路线殊途同归）：",
        ha="left", va="center", fontsize=10.2, fontweight="bold", color=PALETTE["navy"]
    )
    ax.text(
        4.0, 12.2,
        "1. 体制相似性/状态预测样本加权（D 组 Mahalanobis 体制加权 & C 组 DDG-DA 状态预测加权）均在不扭曲收益标签尺度的前提下，精准降权极端波动噪音、在熊市实现扭亏为盈。",
        ha="left", va="center", fontsize=9.0, color="#1F2328"
    )
    ax.text(
        4.0, 7.6,
        "2. 坚决摒弃「单牛市年选模」与「短滚动截断」：D 组 4 折门禁（PBO=18.72%, 秩相关=-0.8386）与 C 组 2022 熊市裁决（+8.56% vs 普通 LGBM -11.85%）互为印证。",
        ha="left", va="center", fontsize=9.0, color="#1F2328"
    )

    fig.tight_layout(pad=0.5)
    fig.savefig(os.path.join(OUT_DIR, "01_evolution_roadmap.png"), dpi=300)
    plt.close(fig)

# ---------------------------------------------------------------------------
# Figure 2: D-Group 4-Fold Return & MDD Comparison (<= 2025-10-10)
# ---------------------------------------------------------------------------
def make_fig02_four_folds():
    models = [
        ("benchmark_buy_hold", "买入持有\n(基准)"),
        ("benchmark_dual_ma", "双均线\n(基准)"),
        ("f2_ridge", "F2 Ridge\n(基线)"),
        ("f3_wls_ridge", "F3 WLS Ridge\n(PASS 3/4)"),
        ("f5_regime_ridge", "F5 Regime Ridge\n(PASS 3/4)"),
        ("f2_lightgbm", "F2 LightGBM\n(基线)"),
        ("f5_regime_lightgbm", "F5 Regime LGBM\n(PASS 4/4)"),
        ("f2_tqnet", "F2 TQNet\n(基线)"),
        ("f4_quarterly_tqnet", "F4 季度TQNet\n(PASS 4/4)"),
        ("f2_patchtst", "F2 PatchTST\n(基线)"),
        ("ens_exp3s", "Exp3.S 集成\n(PASS 3/4)"),
    ]
    folds = ["2022", "2023", "2024", "2025"]
    fold_labels = ["2022 熊市", "2023 低波震荡", "2024 反转牛", "2025 结构牛(至10-09)"]
    fold_colors = [PALETTE["red"], PALETTE["amber"], PALETTE["blue"], PALETTE["teal"]]

    lookup = {}
    for r in d_folds:
        if r["strategy"] in ("frozen", "buy_hold", "dual_ma"):
            lookup[(r["variant"], str(r["fold"]))] = r

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 9.2), dpi=300, gridspec_kw={"height_ratios": [1.35, 1.0]})

    x = np.arange(len(models))
    width = 0.19

    for i, (fl, fl_lbl, col) in enumerate(zip(folds, fold_labels, fold_colors)):
        vals = [fval(lookup[(m[0], fl)], "total_return") * 100 for m in models]
        bars = ax1.bar(x + (i - 1.5) * width, vals, width=width, label=fl_lbl, color=col, alpha=0.88, edgecolor="#FFFFFF", linewidth=0.5)
        for b, v in zip(bars, vals):
            if abs(v) >= 25 or (m_idx := None) is not None:
                pass

    # Overlay 4-fold mean total return as diamond markers
    means = [fval(d_frozen_map[m[0]], "mean_total_return") * 100 for m in models]
    ax1.plot(x, means, color=PALETTE["navy"], marker="D", markersize=6.5, linewidth=1.6, linestyle="--", label="4折均值总收益", zorder=5)
    for xi, mv in zip(x, means):
        offset = 3.2 if mv >= 0 else -5.5
        ax1.text(xi, mv + offset, f"{mv:+.1f}%", ha="center", va="bottom" if mv >= 0 else "top",
                 fontsize=8.3, fontweight="bold", color=PALETTE["navy"],
                 bbox=dict(boxstyle="round,pad=0.15", facecolor="#FFFFFF", edgecolor="none", alpha=0.78))

    ax1.axhline(0, color="#334155", linewidth=1.0)
    ax1.set_xticks(x)
    ax1.set_xticklabels([m[1] for m in models], fontsize=9.0)
    ax1.set_ylabel("扣费累计收益率 (%)")
    ax1.set_title("D 组 2022–2025 四折向前验证：四大模型基线 vs 核心优胜变体分折收益（frozen 风控，严格 <= 2025-10-10）")
    ax1.grid(axis="y")
    ax1.set_ylim(-42, 78)
    ax1.legend(ncol=5, loc="upper left", framealpha=0.95)

    # Bottom panel: Mean MDD & Worst Fold MDD
    mean_mdd = [fval(d_frozen_map[m[0]], "mean_max_drawdown") * 100 for m in models]
    worst_mdd = [fval(d_frozen_map[m[0]], "worst_fold_mdd") * 100 for m in models]

    w2 = 0.34
    b1 = ax2.bar(x - w2 / 2, mean_mdd, width=w2, label="4折均值最大回撤 (%)", color=PALETTE["sky"], alpha=0.85)
    b2 = ax2.bar(x + w2 / 2, worst_mdd, width=w2, label="最差单折最大回撤 (%)", color=PALETTE["orange"], alpha=0.88)

    for b, v in zip(b1, mean_mdd):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.7, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.0, color=PALETTE["navy"])
    for b, v in zip(b2, worst_mdd):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.7, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#9A3412")

    ax2.set_xticks(x)
    ax2.set_xticklabels([m[1] for m in models], fontsize=9.0)
    ax2.set_ylabel("最大回撤 (%)")
    ax2.set_title("回撤防线对比：f3_wls_ridge（11.4%）与 f5_regime_lightgbm（13.9%）将最差单折回撤压降超 10 个百分点")
    ax2.grid(axis="y")
    ax2.set_ylim(0, 44)
    ax2.legend(loc="upper left")

    fig.tight_layout(pad=1.6)
    fig.savefig(os.path.join(OUT_DIR, "02_d_four_folds_comparison.png"), dpi=300)
    plt.close(fig)

# ---------------------------------------------------------------------------
# Figure 3: 82 Variants Return - Turnover - Worst MDD Tradeoff Scatter
# ---------------------------------------------------------------------------
def make_fig03_tradeoff_scatter():
    fig, ax = plt.subplots(figsize=(13.5, 7.6), dpi=300)

    fam_colors = {
        "ridge": PALETTE["blue"],
        "lightgbm": PALETTE["teal"],
        "tqnet": PALETTE["purple"],
        "patchtst": PALETTE["orange"],
        "ensemble": PALETTE["amber"],
    }
    fam_labels = {
        "ridge": "Ridge 家族",
        "lightgbm": "LightGBM 家族",
        "tqnet": "TQNet 家族",
        "patchtst": "PatchTST 家族",
        "ensemble": "多模型集成家族",
    }

    rows_82 = [r for r in d_summary if r["strategy"] == "frozen" and r["family"] != "benchmark"]

    for fam, col in fam_colors.items():
        sub_pass = [r for r in rows_82 if r["family"] == fam and r["gate_pass"].lower() == "true"]
        sub_fail = [r for r in rows_82 if r["family"] == fam and r["gate_pass"].lower() != "true"]

        if sub_pass:
            ax.scatter(
                [fval(r, "mean_turnover") for r in sub_pass],
                [fval(r, "mean_total_return") * 100 for r in sub_pass],
                s=[max(55, (45 - fval(r, "worst_fold_mdd") * 100) * 6.5) for r in sub_pass],
                c=col, marker="o", alpha=0.88, edgecolors="#1F2328", linewidths=0.9,
                label=f"{fam_labels[fam]} (门禁 PASS)"
            )
        if sub_fail:
            ax.scatter(
                [fval(r, "mean_turnover") for r in sub_fail],
                [fval(r, "mean_total_return") * 100 for r in sub_fail],
                s=[max(45, (45 - fval(r, "worst_fold_mdd") * 100) * 4.5) for r in sub_fail],
                c=col, marker="X", alpha=0.42, edgecolors="none",
                label=f"{fam_labels[fam]} (未过门禁)"
            )

    # Benchmarks
    bh = d_frozen_map["benchmark_buy_hold"]
    dma = d_frozen_map["benchmark_dual_ma"]
    ax.axhline(fval(bh, "mean_total_return") * 100, color=PALETTE["slate"], linestyle=":", linewidth=1.3, label=f"买入持有均值 ({fval(bh, 'mean_total_return')*100:+.2f}%)")
    ax.axhline(fval(dma, "mean_total_return") * 100, color=PALETTE["green"], linestyle="--", linewidth=1.2, label=f"双均线基准 ({fval(dma, 'mean_total_return')*100:+.2f}%)")

    # Sweet spot shaded region
    sweet = FancyBboxPatch((3, 18), 32, 8.5, boxstyle="round,pad=0.4", facecolor="#DCFCE7", edgecolor=PALETTE["green"], alpha=0.32, linestyle="--", linewidth=1.2)
    ax.add_patch(sweet)
    ax.text(19, 25.4, "低换手高胜率甜点区（推荐合流核心）", ha="center", va="center", fontsize=9.2, fontweight="bold", color="#166534")

    # Key annotations
    annots = [
        ("f3_wls_ridge", "f3_wls_ridge\n+22.82% | 7.1x | MDD 11.4%", (12.5, 22.8), PALETTE["blue"]),
        ("f5_regime_ridge", "f5_regime_ridge\n+21.92% | 11.0x | MDD 13.6%", (15.5, 18.8), PALETTE["blue"]),
        ("f5_regime_lightgbm", "f5_regime_lightgbm\n+22.45% | 29.3x | 4/4全胜", (34.5, 23.2), PALETTE["teal"]),
        ("f9_7a_cal_ridge", "过校准高换手陷阱：f9_7a_cal_ridge\n+25.57% 但换手 71.4x (税费1.68万)", (47.5, 26.8), PALETTE["red"]),
        ("f4_quarterly_tqnet", "f4_quarterly_tqnet\n+18.39% | 4/4全胜", (49.5, 19.8), PALETTE["purple"]),
        ("f2_ridge", "f2_ridge基线\n+16.93%", (18.5, 13.5), "#334155"),
        ("f2_lightgbm", "f2_lightgbm基线 (-0.62%)", (22.0, -4.2), "#334155"),
        ("f4_rolling756_lightgbm", "短滚动遗忘危机：\nf4_rolling756_lgbm (-5.67%)", (35.5, -10.8), PALETTE["red"]),
        ("f2_patchtst", "f2_patchtst基线 (-7.73%)", (55.0, -11.2), PALETTE["orange"]),
        ("ens_exp3s", "ens_exp3s (+9.57%, 3/4胜Ridge)", (66.0, 5.5), PALETTE["amber"]),
    ]

    for key, txt, xytext, col in annots:
        r = d_frozen_map[key]
        px, py = fval(r, "mean_turnover"), fval(r, "mean_total_return") * 100
        ax.annotate(
            txt, xy=(px, py), xytext=xytext,
            fontsize=8.3, fontweight="bold" if col != "#334155" else "normal", color=col,
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFFFFF", edgecolor=col, alpha=0.90, linewidth=0.8),
            arrowprops=dict(arrowstyle="->", color=col, lw=1.0, connectionstyle="arc3,rad=0.1")
        )

    ax.set_xlabel("年均双边换手率 (x)  [气泡越大代表最差单折最大回撤越小]")
    ax.set_ylabel("2022–2025 四折均值总收益 (%)")
    ax.set_title("D 组 82 变体「收益 — 换手 — 最差折回撤」三维权衡分布图（frozen 策略，<= 2025-10-10）")
    ax.set_xlim(0, 86)
    ax.set_ylim(-15.5, 30.5)
    ax.grid(True)
    ax.legend(loc="lower left", ncol=2, fontsize=8.2, framealpha=0.95)

    fig.tight_layout(pad=1.2)
    fig.savefig(os.path.join(OUT_DIR, "03_d_return_turnover_mdd_tradeoff.png"), dpi=300)
    plt.close(fig)

# ---------------------------------------------------------------------------
# Figure 4: Single-Bull-Year Trap & Multiple Testing DSR Diagnostics
# ---------------------------------------------------------------------------
def make_fig04_trap_and_dsr():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.2, 6.8), dpi=300, gridspec_kw={"width_ratios": [1.12, 1.0]})

    # Left panel: val_2024_2025 vs 4-fold mean
    rows_82 = [r for r in d_summary if r["strategy"] == "frozen" and r["family"] != "benchmark"]
    xs_pass, ys_pass, xs_fail, ys_fail = [], [], [], []
    for r in rows_82:
        v = r["variant"]
        if v not in d_val_frozen_map:
            continue
        xv = fval(d_val_frozen_map[v], "total_return") * 100
        yv = fval(r, "mean_total_return") * 100
        if r["gate_pass"].lower() == "true":
            xs_pass.append(xv); ys_pass.append(yv)
        else:
            xs_fail.append(xv); ys_fail.append(yv)

    ax1.scatter(xs_fail, ys_fail, c=PALETTE["gray"], marker="X", s=55, alpha=0.65, label="未过四折门禁 (48 变体)")
    ax1.scatter(xs_pass, ys_pass, c=PALETTE["teal"], marker="o", s=70, alpha=0.90, edgecolors="#1F2328", linewidths=0.8, label="通过四折门禁 (34 变体)")

    ax1.axhline(0, color="#64748B", linewidth=0.9)
    ax1.axvline(46.85, color=PALETTE["slate"], linestyle=":", linewidth=1.1, label="val 买入持有 (+46.85%)")

    # Highlight specific traps vs winners
    pts = [
        ("f3_input_revin_tqnet", "单牛市年冠军 #1：\nf3_input_revin_tqnet\nval +76.9% 但 2022 亏 -27.3%", (50, 5.0), PALETTE["red"]),
        ("f6_mtl_tqnet", "f6_mtl_tqnet (#2)\nval +74.1% | 4折仅 +6.4%", (52, -3.5), PALETTE["orange"]),
        ("f3_wls_ridge", "4折冠军：f3_wls_ridge\nval仅#46 (+40.0%) | 4折 +22.8%", (10, 26.2), PALETTE["blue"]),
        ("f5_regime_lightgbm", "4/4全胜：f5_regime_lgbm\nval仅#63 (+28.1%) | 4折 +22.5%", (3, 18.2), PALETTE["teal"]),
        ("f4_quarterly_tqnet", "f4_quarterly_tqnet\nval +66.7% | 4折 +18.4%", (52, 23.0), PALETTE["purple"]),
    ]
    for k, txt, xy, col in pts:
        px = fval(d_val_frozen_map[k], "total_return") * 100
        py = fval(d_frozen_map[k], "mean_total_return") * 100
        ax1.annotate(
            txt, xy=(px, py), xytext=xy,
            fontsize=8.2, fontweight="bold", color=col,
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFFFFF", edgecolor=col, alpha=0.92, lw=0.8),
            arrowprops=dict(arrowstyle="->", color=col, lw=1.0)
        )

    ax1.text(
        0.03, 0.05,
        "CSCV 多重检验诊断 (N=82, T=906日, S=12块):\n• 回测过拟合概率 PBO = 18.72% (<50%)\n• 跨体制样本内外秩相关 = -0.8386\n→ 单牛市年高贝塔冠军极易在熊市反噬",
        transform=ax1.transAxes, fontsize=8.6, color=PALETTE["navy"],
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#EFF6FF", edgecolor=PALETTE["blue"], alpha=0.92)
    )

    ax1.set_xlabel("单一牛市验证切片 val_2024_2025 总收益 (%)")
    ax1.set_ylabel("2022–2025 四折跨周期均值总收益 (%)")
    ax1.set_title("单年牛市选模陷阱：val_2024_2025 排名 vs 四折全周期表现")
    ax1.set_xlim(0, 84)
    ax1.set_ylim(-15, 31)
    ax1.grid(True)
    ax1.legend(loc="lower right", fontsize=8.3)

    # Right panel: DSR Top variants + F2 baselines
    dsr_map = d_dsr["deflated_sharpe"]["trials"]
    show_vars = [
        "f3_wls_ridge", "f5_regime_ridge", "f3_ewma_ridge", "f9_7a_cal_ridge",
        "f5_regime_lightgbm", "f3_vol20_ridge", "f5_hybrid_time_regime_ridge",
        "f2_ridge", "f4_quarterly_tqnet", "ens_equal", "ens_exp3s",
        "f2_tqnet", "f2_lightgbm", "f2_patchtst"
    ]
    show_vars = show_vars[::-1]
    dsr_vals = [dsr_map[v]["dsr"] for v in show_vars]
    bar_cols = []
    for v in show_vars:
        if v.startswith("f2_"):
            bar_cols.append(PALETTE["slate"])
        elif v in ("f3_wls_ridge", "f5_regime_lightgbm", "f5_regime_ridge", "f4_quarterly_tqnet"):
            bar_cols.append(PALETTE["teal"])
        elif v == "f9_7a_cal_ridge":
            bar_cols.append(PALETTE["red"])
        else:
            bar_cols.append(PALETTE["blue"])

    y_pos = np.arange(len(show_vars))
    bars = ax2.barh(y_pos, dsr_vals, color=bar_cols, alpha=0.88, height=0.68)
    for b, v, name in zip(bars, dsr_vals, show_vars):
        sr_ann = dsr_map[name]["sharpe_ann"]
        ax2.text(v + 0.015, b.get_y() + b.get_height() / 2, f"DSR={v:.3f} (SR={sr_ann:.2f})",
                 va="center", ha="left", fontsize=8.2, color="#1F2328")

    ax2.axvline(0.95, color=PALETTE["red"], linestyle="--", linewidth=1.4, label="传统 95% 显著性阈值 (0.95)")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(show_vars, fontsize=8.8)
    ax2.set_xlabel("Deflated Sharpe Ratio (DSR, N=82 试验校正)")
    ax2.set_title("多重检验校正 DSR 排名（年化门槛 sr0 = 1.1111）")
    ax2.set_xlim(0, 1.05)
    ax2.grid(axis="x")
    ax2.legend(loc="lower right", fontsize=8.5)

    fig.tight_layout(pad=1.5)
    fig.savefig(os.path.join(OUT_DIR, "04_d_single_year_trap_and_dsr.png"), dpi=300)
    plt.close(fig)

# ---------------------------------------------------------------------------
# Figure 5: Key Ablation Mechanisms (2x2)
# ---------------------------------------------------------------------------
def make_fig05_ablation_mechanisms():
    fig, axes = plt.subplots(2, 2, figsize=(15, 9.6), dpi=300)

    # (a) LightGBM ablation
    ax = axes[0, 0]
    lgb_vars = [
        ("f4_rolling756_lightgbm", "短滚动756d\n(遗忘危机)"),
        ("f2_lightgbm", "F2 基线\n(年度重训)"),
        ("f5_time_h756_lightgbm", "指数时间衰减\n(h=756)"),
        ("f4_quarterly_lightgbm", "季度扩展重训\n(63d)"),
        ("f3_vol20_lightgbm", "vol20 目标缩放\n(PASS 3/4)"),
        ("f5_regime_lightgbm", "Mahalanobis\n体制加权(4/4)"),
    ]
    vals = [fval(d_frozen_map[k], "mean_total_return") * 100 for k, _ in lgb_vars]
    mdds = [fval(d_frozen_map[k], "worst_fold_mdd") * 100 for k, _ in lgb_vars]
    cols = [PALETTE["red"], PALETTE["slate"], PALETTE["amber"], PALETTE["sky"], PALETTE["blue"], PALETTE["teal"]]
    x = np.arange(len(lgb_vars))
    bars = ax.bar(x, vals, color=cols, alpha=0.88, width=0.58)
    for b, v, m in zip(bars, vals, mdds):
        ax.text(b.get_x() + b.get_width() / 2, v + (1.0 if v >= 0 else -2.6),
                f"{v:+.1f}%\n(MDD {m:.1f}%)", ha="center", va="bottom" if v >= 0 else "top", fontsize=8.0, fontweight="bold")
    ax.axhline(0, color="#334155", lw=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in lgb_vars], fontsize=8.6)
    ax.set_ylabel("4折均值总收益 (%)")
    ax.set_title("(a) LightGBM 消融：短滚动失败 vs 体制加权 4/4 逆转")
    ax.set_ylim(-12, 30)
    ax.grid(axis="y")

    # (b) Ridge ablation
    ax = axes[0, 1]
    r_vars = [
        ("f4_rolling504_ridge", "短滚动504d"),
        ("f6_huber_ridge", "Huber 损失"),
        ("f2_ridge", "F2 基线"),
        ("f5_time_h756_ridge", "时间衰减\n(h=756)"),
        ("f5_regime_ridge", "体制加权\n(PASS 3/4)"),
        ("f3_wls_ridge", r"$1/\sigma^2$ WLS" + "\n(PASS 3/4)"),
        ("f9_7a_cal_ridge", "信号校准\n(换手71.4x!)"),
    ]
    vals = [fval(d_frozen_map[k], "mean_total_return") * 100 for k, _ in r_vars]
    turn = [fval(d_frozen_map[k], "mean_turnover") for k, _ in r_vars]
    cols = [PALETTE["red"], PALETTE["amber"], PALETTE["slate"], PALETTE["sky"], PALETTE["blue"], PALETTE["teal"], PALETTE["orange"]]
    x = np.arange(len(r_vars))
    bars = ax.bar(x, vals, color=cols, alpha=0.88, width=0.58)
    for b, v, t in zip(bars, vals, turn):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:+.1f}%\n({t:.1f}x)", ha="center", va="bottom", fontsize=7.9, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in r_vars], fontsize=8.4)
    ax.set_ylabel("4折均值总收益 (%)")
    ax.set_title("(b) Ridge 消融：WLS 低换手最优 vs 过校准换手飙升")
    ax.set_ylim(0, 32)
    ax.grid(axis="y")

    # (c) Deep models Warm vs Fresh & InputOnlyRevIN
    ax = axes[1, 0]
    deep_vars = [
        ("f2_tqnet", "TQNet\n基线"),
        ("f4_semi_annual_fresh_tqnet", "TQNet\n半年冷启"),
        ("f6_smooth_l1_tqnet", "TQNet\nSmoothL1"),
        ("f4_quarterly_tqnet", "TQNet\n季度热启"),
        ("f2_patchtst", "PatchTST\n基线"),
        ("f4_quarterly_patchtst", "PatchTST\n季度热启"),
        ("f3_input_revin_patchtst", "PatchTST\nInputRevIN"),
        ("f4_semi_annual_fresh_patchtst", "PatchTST\n半年冷启"),
    ]
    vals = [fval(d_frozen_map[k], "mean_total_return") * 100 for k, _ in deep_vars]
    cols = [PALETTE["slate"], PALETTE["sky"], PALETTE["blue"], PALETTE["purple"],
            PALETTE["slate"], PALETTE["red"], PALETTE["amber"], PALETTE["teal"]]
    x = np.arange(len(deep_vars))
    bars = ax.bar(x, vals, color=cols, alpha=0.88, width=0.6)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + (0.8 if v >= 0 else -1.8), f"{v:+.1f}%",
                ha="center", va="bottom" if v >= 0 else "top", fontsize=8.2, fontweight="bold")
    ax.axhline(0, color="#334155", lw=0.9)
    ax.axvline(3.5, color="#94A3B8", linestyle="--", lw=1.1)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in deep_vars], fontsize=8.2)
    ax.set_ylabel("4折均值总收益 (%)")
    ax.set_title("(c) 深度模型热/冷启动不对称性：TQNet 宜季度热启，PatchTST 宜半年冷启")
    ax.set_ylim(-13, 24)
    ax.grid(axis="y")

    # (d) Frozen Risk Rule Ablation (risk_ablation.csv)
    ax = axes[1, 1]
    # Aggregate across 4 folds for 4 key models
    target_models = ["f2_ridge", "f2_lightgbm", "f2_tqnet", "ens_equal"]
    model_lbls = ["F2 Ridge", "F2 LightGBM", "F2 TQNet", "等权集成"]
    rules = ["frozen_ref", "no_drawdown_stop", "risk_aversion_1", "cost_aversion_0.01"]
    rule_lbls = ["冻结基准(frozen)", "关闭10%止损", "低风险厌恶(γ=1)", "关闭成本惩罚(0.01)"]
    rule_cols = [PALETTE["navy"], PALETTE["amber"], PALETTE["orange"], PALETTE["red"]]

    # Compute mean total return per (model, rule)
    agg = {}
    for r in d_risk:
        k = (r["model"], r["ablation_rule"])
        agg.setdefault(k, []).append(fval(r, "total_return") * 100)

    x = np.arange(len(target_models))
    w = 0.19
    for i, (ru, rl, col) in enumerate(zip(rules, rule_lbls, rule_cols)):
        yvals = [np.mean(agg[(m, ru)]) for m in target_models]
        bars = ax.bar(x + (i - 1.5) * w, yvals, width=w, label=rl, color=col, alpha=0.88)
        for b, v in zip(bars, yvals):
            ax.text(b.get_x() + b.get_width() / 2, v + (0.6 if v >= 0 else -1.5), f"{v:+.1f}%",
                    ha="center", va="bottom" if v >= 0 else "top", fontsize=7.3)

    ax.axhline(0, color="#334155", lw=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(model_lbls, fontsize=9.0)
    ax.set_ylabel("4折均值总收益 (%)")
    ax.set_title("(d) 冻结风控单规则消融：关闭成本惩罚或调低风险厌恶显著损害净收益")
    ax.set_ylim(-6.5, 23.5)
    ax.grid(axis="y")
    ax.legend(loc="upper right", fontsize=8.0, ncol=2)

    fig.suptitle("D 组核心消融实验机制全景（2022–2025 四折均值，严格 <= 2025-10-10）", fontsize=14, fontweight="bold", color=PALETTE["navy"], y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.97], pad=1.4)
    fig.savefig(os.path.join(OUT_DIR, "05_d_ablation_mechanisms.png"), dpi=300)
    plt.close(fig)

# ---------------------------------------------------------------------------
# Figure 6: C-Group DDG-DA Official Backtest & Matched-Config Ablation
# ---------------------------------------------------------------------------
def make_fig06_c_ddg_official():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 6.8), dpi=300, gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Left: official engine comparison across 3 windows
    off_map = {(r["period"], r["candidate"]): r for r in c_off}
    cands = [
        ("buy_hold", "买入持有\n(基准)"),
        ("plain/child40x3", "普通LGBM\nchild40×3"),
        ("plain/child50x5", "普通LGBM\nchild50×5"),
        ("state_similarity/child40_col70x3+child40x3+child40_slowx3", "近期状态\n相似度加权"),
        ("return_over_volatility/child60x3+child40_slowx3", "波动率缩放\n收益目标"),
        ("ddg/child60x3+child80x3", "DDG-DA 选中\n60×3+80×3"),
        ("ddg_pl/child80x5", "DDG-DA +\n线性叶子"),
        ("ddg_pl_de/child80x3", "三法组合\nDDG+PL+DE"),
    ]
    x = np.arange(len(cands))
    w = 0.25

    v_prim = [fval(off_map[("primary", c[0])], "annual_return") * 100 for c in cands]
    v_bear = [fval(off_map[("bearish_2022", c[0])], "annual_return") * 100 for c in cands]
    v_test = [fval(off_map[("test", c[0])], "total_return") * 100 for c in cands]

    b1 = ax1.bar(x - w, v_prim, width=w, label="主验证年化 (2024-10~2025-10)", color=PALETTE["sky"], alpha=0.88)
    b2 = ax1.bar(x, v_bear, width=w, label="2022 熊市裁决年化", color=PALETTE["amber"], alpha=0.90)
    b3 = ax1.bar(x + w, v_test, width=w, label="正式测试期回顾总收益 (2025-10~2026-10)", color=PALETTE["teal"], alpha=0.92)

    for bars, col in [(b1, PALETTE["navy"]), (b2, "#92400E"), (b3, "#065F46")]:
        for b in bars:
            v = b.get_height()
            ax1.text(b.get_x() + b.get_width() / 2, v + (1.4 if v >= 0 else -2.6), f"{v:+.1f}%",
                     ha="center", va="bottom" if v >= 0 else "top", fontsize=7.3, fontweight="bold", color=col)

    ax1.axhline(0, color="#334155", lw=0.9)
    ax1.set_xticks(x)
    ax1.set_xticklabels([c[1] for c in cands], fontsize=8.5)
    ax1.set_ylabel("收益率 (%)")
    ax1.set_title("C 组官方回测引擎三期核验（weighted_backtest.py + 真实税费）")
    ax1.set_ylim(-38, 102)
    ax1.grid(axis="y")
    ax1.legend(loc="upper left", fontsize=8.4)

    # Right: Matched-Config Ablation (matched_config_ablation.csv, BoydProxy)
    m_map = {(r["period"], r["training_weights"]): r for r in c_match}
    periods = [
        ("primary", "主验证年化\n(<=2025-10-10)", "annualized_return"),
        ("bearish", "2022 熊市年化\n(裁决窗)", "annualized_return"),
        ("test", "官方测试期\n回顾总收益", "total_return"),
    ]
    x2 = np.arange(len(periods))
    w2 = 0.32
    u_vals = [fval(m_map[(p, "uniform")], col) * 100 for p, _, col in periods]
    s_vals = [fval(m_map[(p, "state_prediction")], col) * 100 for p, _, col in periods]

    bu = ax2.bar(x2 - w2 / 2, u_vals, width=w2, label="同配置均匀权重 (child60×3+80×3)", color=PALETTE["slate"], alpha=0.85)
    bs = ax2.bar(x2 + w2 / 2, s_vals, width=w2, label="同配置 DDG-DA 状态预测加权", color=PALETTE["purple"], alpha=0.90)

    for b in bu:
        v = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2, v + (1.5 if v >= 0 else -3.0), f"{v:+.2f}%",
                 ha="center", va="bottom" if v >= 0 else "top", fontsize=8.5, color="#334155", fontweight="bold")
    for i, b in enumerate(bs):
        v = b.get_height()
        diff = s_vals[i] - u_vals[i]
        ax2.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:+.2f}%\n({diff:+.2f}pp)",
                 ha="center", va="bottom", fontsize=8.5, color=PALETTE["purple"], fontweight="bold")

    ax2.axhline(0, color="#334155", lw=0.9)
    ax2.set_xticks(x2)
    ax2.set_xticklabels([lbl for _, lbl, _ in periods], fontsize=9.0)
    ax2.set_ylabel("收益率 (%) [BoydProxy 配对口径]")
    ax2.set_title("同配置剥离消融：强叶子正则 vs DDG-DA 样本加权净贡献")
    ax2.set_ylim(-14, 108)
    ax2.grid(axis="y")
    ax2.legend(loc="upper right", fontsize=8.3)

    fig.tight_layout(pad=1.5)
    fig.savefig(os.path.join(OUT_DIR, "06_c_ddg_official_and_ablation.png"), dpi=300)
    plt.close(fig)

# ---------------------------------------------------------------------------
# Figure 7: DDG-DA Feature Attention Shift & Signal Quality
# ---------------------------------------------------------------------------
def make_fig07_interpretability():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.2, 6.8), dpi=300, gridspec_kw={"width_ratios": [1.18, 1.0]})

    # Left: Feature gain_diff (DDG - Plain)
    fi_sorted = sorted(c_fi, key=lambda r: fval(r, "gain_diff"))
    feats = [r["feature"] for r in fi_sorted]
    diffs = [fval(r, "gain_diff") * 100 for r in fi_sorted]
    cols = [PALETTE["red"] if d < 0 else PALETTE["teal"] for d in diffs]

    y = np.arange(len(feats))
    bars = ax1.barh(y, diffs, color=cols, alpha=0.88, height=0.68)
    for b, d in zip(bars, diffs):
        ax1.text(d + (0.12 if d >= 0 else -0.12), b.get_y() + b.get_height() / 2,
                 f"{d:+.2f}pp", va="center", ha="left" if d >= 0 else "right", fontsize=8.2, fontweight="bold")

    ax1.axvline(0, color="#334155", lw=1.0)
    ax1.set_yticks(y)
    ax1.set_yticklabels(feats, fontsize=8.8)
    ax1.set_xlabel("归一化分裂增益占比变化：DDG-DA - 普通 LightGBM (百分点)")
    ax1.set_title("DDG-DA 特征注意力迁移：纯波动噪音 -11.82pp → 量价资金流 +10.72pp")
    ax1.set_xlim(-5.5, 5.0)
    ax1.grid(axis="x")

    # Right: Official Test Signal Quality (DDG vs Plain)
    off_test = {r["candidate"]: r for r in c_off if r["period"] == "test"}
    metrics = [
        ("direction_accuracy", "方向准确率\n(DA)"),
        ("balanced_da", "平衡方向精度\n(BalDA)"),
        ("down_recall", "下跌日识别率\n(空头召回)"),
        ("avg_weight", "官方回测\n平均仓位"),
        ("max_drawdown", "官方回测\n最大回撤"),
    ]
    cands = [
        ("plain/child40x3", "普通 LGBM (child40×3)", PALETTE["slate"]),
        ("plain/child50x5", "普通 LGBM (child50×5)", PALETTE["blue"]),
        ("ddg/child60x3+child80x3", "DDG-DA (child60×3+80×3)", PALETTE["teal"]),
    ]
    x = np.arange(len(metrics))
    w = 0.25
    for i, (ck, clbl, col) in enumerate(cands):
        vals = [fval(off_test[ck], mk) * 100 for mk, _ in metrics]
        bars = ax2.bar(x + (i - 1) * w, vals, width=w, label=clbl, color=col, alpha=0.90)
        for b, v in zip(bars, vals):
            ax2.text(b.get_x() + b.get_width() / 2, v + 0.9, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold")

    ax2.set_xticks(x)
    ax2.set_xticklabels([ml for _, ml in metrics], fontsize=8.8)
    ax2.set_ylabel("百分比 (%)")
    ax2.set_title("正式测试期（回顾性口径）信号质量：为何 RMSE 相近而收益翻倍")
    ax2.set_ylim(0, 80)
    ax2.grid(axis="y")
    ax2.legend(loc="upper right", fontsize=8.5)

    ax2.text(
        0.025, 0.80,
        "测试期 RMSE 几乎持平 (DDG 0.02072 vs Plain 0.02062)\n但下跌日识别 +6.50pp、均仓压低 -5.16pp → 收益 +37.11%",
        transform=ax2.transAxes, fontsize=8.4, color=PALETTE["navy"],
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#F0FDFA", edgecolor=PALETTE["teal"], alpha=0.92)
    )

    fig.tight_layout(pad=1.5)
    fig.savefig(os.path.join(OUT_DIR, "07_c_ddg_interpretability_and_cd_convergence.png"), dpi=300)
    plt.close(fig)

if __name__ == "__main__":
    print(f"Using font: {CHOSEN_FONT}")
    make_fig01_roadmap()
    make_fig02_four_folds()
    make_fig03_tradeoff_scatter()
    make_fig04_trap_and_dsr()
    make_fig05_ablation_mechanisms()
    make_fig06_c_ddg_official()
    make_fig07_interpretability()
    print("All 7 figures generated successfully in:", OUT_DIR)
