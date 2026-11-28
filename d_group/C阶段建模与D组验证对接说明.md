# C 阶段建模与 D 组验证对接说明

> **适用对象**：成员 C（eason，新模型与核心调优）、成员 D（Andy，多折验证、消融实验与复现打包）  
> **基准提交**：上游仓库 `main`（`71b4bfa`），不改动 `dataset/revised/`、`config/strategy_frozen.json` 与 `src/` 原有模块。

---

## 一、 核心硬性边界（C / D 共同遵守）

1. **严格防泄露时间线**：
   - 全部特征构造、训练集缩放、内层早停、超参调优、样本权重拟合与模型筛选**严格限定在 `date <= 2025-10-10`**。
   - 严禁读取 `dataset/revised/test/`、`outputs/preds/`、`outputs/metrics/test_metrics.csv`、`outputs/metrics/strategy_metrics.csv` 或参考官方测试期（`2025-10-10 ~ 2026-10-23`）表现来反向改参或选模。
2. **统一预测目标与回测口径**：
   - 策略与回测只消费**可交易收益率**：信号日 $t$ 收盘后预测下一交易日开盘至再下一交易日开盘的收益率
     $$y_{\text{trade}, t} = \frac{\text{open}[t+2]}{\text{open}[t+1]} - 1$$
   - 回测引擎统一使用仓库 `src/weighted_backtest.py` + `config/strategy_frozen.json`（初始资金 100,000 元、次日开盘成交、T+1、双向佣金万 3 最低 5 元、双向过户费万 0.1、卖出印花税万 5、零滑点）。
3. **四折向前验证日期（直接复用 `d_group/baselines/folds.csv`）**：

| 折标识 | 训练信号起止（含边界净化） | 评价信号起止（`eval_signal`） | 回测窗口（`backtest`） | 训练行数 | 评价信号行数 |
|---|---|---|---|---:|---:|
| `2022` | `2010-07-02 ~ 2021-12-29` | `2022-01-04 ~ 2022-12-28` | `2022-01-04 ~ 2022-12-30` | 2,796 | 240 |
| `2023` | `2010-07-02 ~ 2022-12-28` | `2023-01-03 ~ 2023-12-27` | `2023-01-03 ~ 2023-12-29` | 3,038 | 240 |
| `2024` | `2010-07-02 ~ 2023-12-27` | `2024-01-02 ~ 2024-12-27` | `2024-01-02 ~ 2024-12-31` | 3,280 | 240 |
| `2025` | `2010-07-02 ~ 2024-12-27` | `2025-01-02 ~ 2025-09-30` | `2025-01-02 ~ 2025-10-09` | 3,522 | 182 |

> 说明：每折内层如需早停或验证，必须按 `d_group_experiments/data_pipeline.py` 的 `make_purged_inner_split()` 执行 `>= 2` 日净化隔离 + `5` 日禁闭间隔（`idx_gap >= 8`），严禁把整段外层评价折拿来做早停。

---

## 二、 D 组已完成摸底结论与给 C 的直接参考

D 组已在 `<= 2025-10-10` 上对四大模型家族（`Ridge`、`LightGBM`、`TQNet`、`PatchTST`）系统跑完了 **6 大方向 + 4 项补充方案共 82 个变体** 的消融验证（详见 `d_group/创业板指指数增强_多方向优化方案与消融实验报告.md`），其中 **34/82** 通过成员 D 留存门禁（`frozen` 风控下至少 **`3/4` 折**总收益击败同家族基线，且最差单折最大回撤恶化 **`<= +2.0 pp`**）。

### 1. 实证表现最稳的优胜分支（推荐 C 优先沿用或组合）

| 模型分支 | 优化机制 | 4 折均值收益 | 4 折均值夏普 | 最差折 MDD | 年均换手 | 通过门禁 |
|---|---|---:|---:|---:|---:|:---|
| **`f5_regime_lightgbm`** | 4 维状态特征 Mahalanobis 相似性样本加权（`LedoitWolf`） | **+22.45%** | **1.0719** | **13.86%** | 29.25x | **4/4 全胜**（vs `f2_lightgbm -0.62%`） |
| **`f3_wls_ridge`** | $1/\hat{\sigma}_t^2$ 异方差加权最小二乘（训练集 5%–95% 截尾） | **+22.82%** | 0.9238 | **11.41%** | **7.12x** | **3/4**（DSR `0.6051` 全场最高） |
| **`f5_regime_ridge`** | Mahalanobis 体制相似性加权 Ridge | +21.92% | 1.0233 | 13.59% | 10.96x | 3/4 |
| **`f4_quarterly_tqnet`** | 季度（63 日）热启动微调重训 `TQNet` | +18.39% | 0.5302 | 26.88% | 47.77x | **4/4 全胜**（vs `f2_tqnet +9.75%`） |
| **`ens_exp3s`** | 严格 2 日兑现滞后的在线对抗权重集成 | +9.57% | 0.6472 | 19.74% | 66.50x | **3/4 击败 `f2_ridge`** |

### 2. 给 C 的 4 条避坑提示

1. **不要只看 `val_2024_2025` 单一牛市年选模**：82 个变体在“前 3 折 vs 第 4 折”及单牛市验证集上的样本内外秩相关为 **`-0.8386`**（如 `f3_input_revin_tqnet` 在 `val_2024_2025` 达 `+76.89%`，但在 2022 熊市折亏 `-27.30%`）。
2. **LightGBM 单纯做目标波动率缩放不稳**：原路线设想的 `vol20` 目标缩放（训练除以 `ret_vol_20`、预测乘回 `ret_vol_20`）在树模型上可能因高波期间放大预测幅值而触发风控频繁切仓；相比之下，**体制相似性加权（`f5_regime_lightgbm`）** 保持原始收益标签尺度，同时跨时空召回高波/低波相似样本，4 折稳定性大幅领先。
3. **序列模型不要开启原生 `use_revin=True`**：`vendor/tqnet` 与 `vendor/patchtst` 原生 `RevIN` 会拿 16 维特征统计量去反归一化 1 维收益率输出端，导致量纲崩溃；请使用 `d_group_experiments/models_core.py` 中实现的因果 **`InputOnlyRevIN`**。
4. **多模型集成时先踢掉未改进的弱基线**：原生 `f2_patchtst` 4 折均值为 `-7.73%`，直接混入等权池会拖累整体；建议直接组合通过门禁的三强分支：**`f3_wls_ridge` + `f5_regime_lightgbm` + `f4_quarterly_tqnet`**。

---

## 三、 C $\rightarrow$ D 标准预测交接格式与一键验证命令

如果 C 训练了新的候选模型或改参变体，**无需重写回测或策略代码**，只需按每折的 `eval_signal_first ~ eval_signal_last` 导出 CSV 即可直接接入 D 组评估。

### 1. 预测 CSV 字段约定

文件名建议：`preds_c/fold_<year>/<model_name>.csv`（按 `date` 严格升序，`0.01` 表示预测上涨 `1%`）：

| 列名 | 是否必需 | 说明 |
|---|---|---|
| `date` | **必需** | 信号日（`YYYY-MM-DD`，必须覆盖对应折全部 `eval_rows` 日期，无重复、无缺失） |
| `pred_trade_ret` | **必需** | 信号日收盘后预测的下一开盘至再下一开盘交易收益率（兼容旧字段 `y_pred_ret`） |
| `return_start_date` | 建议 | 成交买入日（`t+1` 开盘日，用于自动对账） |
| `return_end_date` | 建议 | 收益兑现日（`t+2` 开盘日，用于自动对账） |
| `y_true_ret` | 建议 | 仅用于离线评分核对的真实交易收益率，严禁传入策略 |

### 2. 一键跑 2×2 消融与含费回测（在仓库根目录执行）

下面以验证 `fold_2025`（`2025-01-02 ~ 2025-10-09`）为例，将 `--prediction` 路径替换为 C 导出的 CSV 即可同台对比（`sign` 裸信号 vs 冻结 `CostAwareStrategy` vs `Buy & Hold` / `Dual MA`）：

```zsh
# 1) 先生成截至 2025-10-10 的无泄露行情切片（放临时目录，不污染仓库）
TMP_D=$(mktemp -d)
python -c "import pandas as pd; df=pd.read_csv('data/clean_prices.csv'); df[df['date']<='2025-10-10'].to_csv('$TMP_D/clean_prices_cutoff.csv', index=False)"

# 2) 运行对比与 2x2 消融（--output 须指向尚不存在的新目录）
python d_group/experiment_d.py \
  --prices "$TMP_D/clean_prices_cutoff.csv" compare \
  --start 2025-01-02 --end 2025-10-09 \
  --config config/strategy_frozen.json \
  --output "$TMP_D/c_vs_d_2025" \
  --prediction c_candidate=/path/to/c_fold_2025.csv \
  --prediction d_wls_ridge=d_group/d_group_experiments/results/preds/fold_2025/f2_ridge.csv \
  --prediction d_ens_equal=d_group/d_group_experiments/results/preds/fold_2025/ens_equal.csv

cat "$TMP_D/c_vs_d_2025/summary.csv"
rm -rf "$TMP_D"
```

### 3. 直接在 Python 中复用 D 组回测与留存门禁模块

```python
from d_group_experiments.backtest_eval import evaluate_prediction_on_window, load_frozen_strategy
from d_group_experiments.data_pipeline import load_clean_prices
from d_group_experiments import ML_REPO_ROOT

prices = load_clean_prices(ML_REPO_ROOT)
cfg, _ = load_frozen_strategy(ML_REPO_ROOT)
# pred_series: 以信号日 DatetimeIndex 为索引的 pred_trade_ret
sign_metrics, frozen_metrics, _ = evaluate_prediction_on_window(
    prices, pred_series, start_date, end_date, cfg
)
```

---

## 四、 联合锁定与官方测试期收口流程

1. **第一阶段（当前，严格 `<= 2025-10-10`）**：C 与 D 在 `2022–2025` 四折上对比各自候选方案与三强组合，确认最终出战配置（目标：高胜率击败基线 + 压低最差折回撤 + 控制换手税费）。
2. **第二阶段（全组锁定后）**：由组长登记最终提交号与锁定配置，**一次性**在官方投资期（`2025-10-10 ~ 2026-10-23`）跑出最终预测、含费回测与逐日净值曲线，交由组长 `src/evaluate.py` 补全报告图表 `02_equity_drawdown.png` 与最终汇总表。
3. **第三阶段（12 月中旬打包前）**：D 运行 `verify_delivery.py`、`tests/` 及 `d_group/d_group_experiments/tests/test_compliance.py`，在空目录完成端到端复现核查。
