# 机器学习大作业 C 组交付包

项目为创业板指（399006）交易收益预测。模型使用交易日 T 收盘时已知的特征，预测 T+1 开盘到 T+2 开盘的收益率。CSV 中的 `prediction` 用小数表示，例如 `0.01` 表示预测收益 +1%。

## 文件

| 文件或目录 | 内容 |
| --- | --- |
| [实验报告](results/实验结论.md) | 数据时间划分、策略假设、选参规则、结果和同配置消融 |
| [完整调参记录](results/validation_search.csv) | 主实验 231 条候选评估，含搜索阶段、配置、种子次数、树数、收益、回撤、夏普和预测误差 |
| [入围结果](results/finalists.csv) | 15 个方案的主验证、2022 年验证、回顾性回测和裁决结果 |
| [冻结配置](results/frozen_selection.json) | 正式区间打分前冻结的入围配置和最终选择 |
| [逐日预测](results/test_predictions.csv) | 15 个方案各自的 250 条正式区间逐日预测，以及对应标签和日期 |
| [模型索引](models/index.json) | 15 个入围交易方案的 LightGBM 原生模型和预处理参数。选中的 DDG-DA 加权方案在 `models/ddg/`，包含 6 个子模型 |
| [训练代码](code/train_return_tuned.py) | 主实验训练和搜索。另含 [回测代码](code/boyd_proxy.py)、[补充实验](code/train_return_supplement.py)、[区间校准](code/calibrate_quantile_interval.py)、[模型导出](code/export_frozen_models.py)和 [加载与推理](code/predict_saved.py) |
| [集成数量](results/ensemble_size_summary.csv) | 普通 LightGBM 的 1–30 模型比较，逐个种子排列见 [明细](results/ensemble_size_trials.csv) |
| [同配置消融](results/matched_config_ablation.csv) | 参数相同的加权与均匀权重对照 |
| `data/` | A 提供的清洗行情、特征、标签和预处理定义，供复现使用 |
| [B 的原调参说明](references/金融模型调参方法总结_20261129.md) | 收益选参和 2022 年裁决的原始约定 |

模型文件是冻结后用于正式区间逐日预测的版本。搜索中的候选、模型数量补查和分位数上下界可按随附脚本重算。模型目录保存的是 15 个入围交易预测方案，分位数方案保存交易所用的中位数模型。

回测是按 B 的文档参数重建的单资产 Boyd 近似。仓位、费率和记账采用包内实现。正式区间收益是历史回顾性结果。

## 运行

用 Python 3.12，在解压后的本文件所在目录执行。依赖固定在 [requirements.txt](requirements.txt)，运行使用 CPU。

```powershell
python -m pip install -r requirements.txt
```

直接用保存好的模型生成逐日预测，训练无需重跑。默认加载选中模型，也可以用 `--model` 指定模型索引里的名称。

```powershell
python code/predict_saved.py --out ddg_predictions.csv
python code/predict_saved.py --model plain_child50x5 --out plain_predictions.csv
python code/predict_saved.py --verify results/test_predictions.csv
```

需要重新训练、调参和导出模型时执行以下命令。新生成的结果保存在 `reproduced/`。

```powershell
python reproduce.py
```
