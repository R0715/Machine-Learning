# D 组独立交付目录（验证、消融实验与 C/D 对接）

本目录集中存放**成员 D（Andy）**的所有交付物，完全独立于仓库原有 `src/`、`dataset/`、`config/strategy_frozen.json`、`outputs/` 与 `runs/` 目录，确保上游冻结资产与 `verify_delivery.py` 零改动通过。

## 目录结构

| 路径 | 说明 |
|---|---|
| `模型优化方法设计_演进心路历程与团队协作串联报告.pdf` / `.md` | 串联 D 组 82 变体消融与 C 组 `DDG-DA` 跟进的演进心路与可视化总结报告（含 7 张 300-DPI 图表） |
| `report_figures/` | 报告高清可视化图表（`01`–`07` PNG）及复现/导出脚本（`generate_report_figures.py`、`export_report_pdf.py`） |
| `C阶段建模与D组验证对接说明.md` | 给成员 C（eason）的建模避坑、预测交接格式与一键验证命令 |
| `创业板指指数增强_多方向优化方案与消融实验报告.md` | 961 行完整研究报告（6 大核心方向 + 4 项补充方案、82 变体实证、47 篇核验文献） |
| `创业板指指数增强_论文调研与实验路线.md` | 11 月 24 日小组实验路线讨论稿（留存追溯） |
| `D组回测与消融说明.md` | 初版 D 组回测与 `experiment_d.py` 说明 |
| `experiment_d.py` | 四折划分与预测对比脚本（已适配在 `d_group/` 下自动定位仓库根目录） |
| `baselines/` | 归档的 `folds.csv`（2022–2025 四折日期）与 `validation_summary.csv` |
| `d_group_experiments/` | 完整可复现实验包、自动化合规测试（`tests/test_compliance.py`）与 `results/` 全量输出 |

## 快速验证命令（在仓库根目录 `Machine-Learning/` 下执行）

> 如使用独立的虚拟环境（如 `/tmp/chinext_ml_venv`），将命令中的 `python` / `pytest` 替换为对应解释器即可；依赖清单见 `d_group/d_group_experiments/requirements_d.txt`。

```zsh
# 1. 验证仓库原有上游产物与 SHA-256 完整性（必须全部通过）
python verify_delivery.py
python -m unittest discover -s tests -v

# 2. 运行 D 组 9 项自动化防泄露 / T+1 / 税费 / 接口一致性测试
PYTHONPATH=.:d_group pytest -v -k "not determinism" d_group/d_group_experiments/tests/test_compliance.py

# 3. 验证 experiment_d.py 与 results/preds/ 零误差对齐（fold_2025 示例）
TMP_D=$(mktemp -d)
python -c "import pandas as pd; df=pd.read_csv('data/clean_prices.csv'); df[df['date']<='2025-10-10'].to_csv('$TMP_D/clean_prices_cutoff.csv', index=False)"
python d_group/experiment_d.py \
  --prices "$TMP_D/clean_prices_cutoff.csv" compare \
  --start 2025-01-02 --end 2025-10-09 \
  --config config/strategy_frozen.json \
  --output "$TMP_D/replay_2025" \
  --prediction f2_ridge=d_group/d_group_experiments/results/preds/fold_2025/f2_ridge.csv \
  --prediction ens_equal=d_group/d_group_experiments/results/preds/fold_2025/ens_equal.csv
cat "$TMP_D/replay_2025/summary.csv"
rm -rf "$TMP_D"

# 4. 如需从头全量重跑 82 个消融变体（Apple Silicon 可用 --device mps，通用 CPU 用 --device cpu）
PYTHONPATH=.:d_group python -m d_group_experiments.run_all_experiments --device cpu --seed 42 --batch-size 128
```

详细模块说明、环境版本矩阵与 SHA-256 清单见 [d_group_experiments/README.md](d_group_experiments/README.md)。
