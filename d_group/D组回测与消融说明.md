# 创业板指指数增强 D 组回测与消融

2026 年 11 月 24 日 · 基于仓库提交 `71b4bfa9ec5ba9a2b4b834cf62729612d748c82a`

这次跑通了从交易收益预测 CSV 到含费回测、逐日净值和成交记录的流程。四折日期已按原始清洗行情和现有 16 列 LightGBM 特征重新生成。旧验证集用于检查实验入口，目前尚未训练或评价波动标准化 LightGBM。

## 旧验证集对照

| 预测 | 调仓规则 | 累计收益 | 最大回撤 | 费用 |
|---|---|---:|---:|---:|
| LightGBM | 正值持有，否则空仓 | 60.46% | 10.27% | 6,060.08 元 |
| LightGBM | B 的分档仓位与风控 | 54.24% | 7.03% | 3,622.63 元 |
| Ridge | 正值持有，否则空仓 | 39.32% | 22.23% | 3,248.49 元 |
| Ridge | B 的分档仓位与风控 | 48.51% | 6.09% | 655.99 元 |
| — | 买入持有 | 46.85% | 25.24% | 30.99 元 |
| — | 5/20 日双均线 | 51.67% | 11.63% | 694.86 元 |

验证回测从 2024-10-11 收盘至 2025-10-10 收盘，两个模型按相同的 **241 个可评分信号**比较。各组从 10 万元开始，用同一个回测引擎和组内税费，收盘信号次日开盘执行，末日按收盘价计值。模型的可评分信号用完后保持原持仓，传统基准依其自身规则决策。换手按每笔成交金额除以该笔成交前的开盘资产，再在本段内求和。1 表示累计成交相当于 100% 的仓位。

旧预测和冻结策略均来自开发归档，验证期曾参与开发过程。上表可说明固定同一份 LightGBM 预测时，切换整套风控伴随回撤与收益同时下降。要判断其中一条具体规则的贡献，需要单独开关该规则。正式比较原始标签与波动标准化标签时，用重新训练的逐折预测。

官方投资期只用原仓库入口复跑了四个已交付模型的冻结策略。期末资产、最大回撤、费用及成交笔数与归档表一致，未用这段结果做新选参。仓库 22 项测试通过。

## 文件

| 文件 | 内容 |
|---|---|
| `experiment_d.py` | 放到原仓库根目录使用，复用现有策略、税费、特征与回测模块 |
| `folds.csv` | 2022、2023、2024、2025 年投资期前的训练、验证和回测日期 |
| `validation/summary.csv` | 旧验证集四组对照及两条传统基准的指标 |
| `validation/equity.csv` 与 `validation/trades.csv` | 每组的逐日净值、仓位、回撤和成交明细 |
| `validation/inputs.json` | 预测、行情与冻结配置的输入哈希 |
| `archive_replay_check.csv` | 官方投资期四个既有模型的归档核对结果 |

## 复现

将 `experiment_d.py` 复制到上述 GitHub [仓库](https://github.com/R0715/Machine-Learning/tree/71b4bfa9ec5ba9a2b4b834cf62729612d748c82a) 根目录，使用仓库的 Python 环境运行。脚本只做数据分段和回测，不依赖 LightGBM 或 PyTorch。

```sh
python experiment_d.py folds --output work/d_folds.csv

python experiment_d.py compare \
  --prediction lightgbm=runs/20261119_233827_annualret_final_cd62b2/cpu/trade/lightgbm/validation_predictions.csv \
  --prediction ridge=runs/20261119_233827_annualret_final_cd62b2/cpu/trade/ridge/validation_predictions.csv \
  --start 2024-10-11 --end 2025-10-10 --output work/d_validation
```

输出使用新路径。已有结果保留在原处。

新实验逐折使用 `folds.csv` 的 `backtest_start`、`backtest_end`，把两份预测换成 eason 当折输出。预测表最少包含 `date,pred_trade_ret`，其中 `date` 是信号日，`0.01` 代表上涨 1%。两份表须拥有完全相同的信号日，优先按 `eval_signal_first` 到 `eval_signal_last` 导出。仓库旧版交易验证表的 `y_pred_ret` 也能读取。若提供标签结束日或真实收益，脚本会与开盘到开盘的行情标签核对。
