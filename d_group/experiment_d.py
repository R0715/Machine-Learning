"""用组内回测引擎比较同一时段的交易预测，并生成向前验证分段。"""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

_HERE = Path(__file__).resolve()
ROOT = _HERE.parents[1] if (_HERE.parents[1] / "config/strategy_frozen.json").is_file() else _HERE.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backtest_research import load_frozen_config
from src.backtest import benchmark_weights
from src.config import Config
from src.features import build_features
from src.strategy import CostAwareStrategy
from src.weighted_backtest import TRADE_COLUMNS, run_backtest


DATE_FORMAT = "%Y-%m-%d"
FOLD_BOUNDARIES = ("2022-01-01", "2023-01-01", "2024-01-01", "2025-01-01", "2025-10-10")


def read_dated_csv(path):
    frame = pd.read_csv(path, index_col="date", float_precision="round_trip", encoding="utf-8-sig")
    frame.index = pd.DatetimeIndex(pd.to_datetime(frame.index, format=DATE_FORMAT), name="date")
    if frame.index.hasnans or not frame.index.is_unique or not frame.index.is_monotonic_increasing:
        raise ValueError(f"{path} 的 date 必须按时间升序排列且无重复或缺失值。")
    return frame


def labels_for(prices):
    """信号日 t 对应 t+1 开盘至 t+2 开盘，末端缺失标签保留为空。"""
    sessions = prices.index.to_series()
    return pd.DataFrame({
        "return_start_date": sessions.shift(-1),
        "return_end_date": sessions.shift(-2),
        "actual": prices.open.shift(-2) / prices.open.shift(-1) - 1.0,
    })


def fold_calendar(prices, feature_recipe):
    cutoffs = pd.to_datetime(FOLD_BOUNDARIES)
    historical = prices.loc[prices.index < cutoffs[-1]]
    columns = json.loads(feature_recipe.read_text(encoding="utf-8"))["lightgbm_columns"]
    features = build_features(historical).loc[:, columns]
    labels = labels_for(historical)
    usable = np.isfinite(features).all(axis=1) & labels.actual.notna()
    labels = labels.loc[usable]
    rows = []
    for start, end in zip(cutoffs[:-1], cutoffs[1:]):
        train = labels.loc[labels.return_end_date < start]
        evaluation = labels.loc[(labels.index >= start) & (labels.return_end_date < end)]
        days = historical.index[(historical.index >= start) & (historical.index < end)]
        if train.empty or evaluation.empty or not evaluation.index.equals(days[:-2]):
            raise ValueError(f"{start.year} 折缺少完整的特征或标签。")
        rows.append({
            "fold": str(start.year),
            "train_signal_first": train.index[0],
            "train_signal_last": train.index[-1],
            "train_label_end_last": train.return_end_date.iloc[-1],
            "train_rows": len(train),
            "eval_signal_first": evaluation.index[0],
            "eval_signal_last": evaluation.index[-1],
            "eval_label_end_last": evaluation.return_end_date.iloc[-1],
            "eval_rows": len(evaluation),
            "backtest_start": days[0],
            "backtest_end": days[-1],
        })
    return pd.DataFrame(rows)


def forecast_from(frame, labels, name):
    # 仓库交付用 pred_trade_ret，归档 trade/ 验证文件用 y_pred_ret。
    for column in ("pred_trade_ret", "y_pred_ret"):
        if column in frame:
            break
    else:
        raise ValueError(f"{name} 缺少 pred_trade_ret 或 y_pred_ret。")
    days = labels.index
    if not frame.index.equals(days[:-2]) and not frame.index.equals(days[:-1]):
        raise ValueError(f"{name} 的日期须完整覆盖本段可评分信号，可额外提供倒数第 2 个交易日的信号。")
    forecast = pd.to_numeric(frame[column], errors="raise")
    if not np.isfinite(forecast.to_numpy()).all():
        raise ValueError(f"{name} 的预测值包含空值或无穷大。")
    for date_column in ("return_start_date", "return_end_date"):
        if date_column in frame:
            dates = pd.to_datetime(frame[date_column], format=DATE_FORMAT)
            if not dates.equals(labels.loc[frame.index, date_column]):
                raise ValueError(f"{name} 的 {date_column} 与行情不符。")
    actual = labels.loc[forecast.index, "actual"].dropna()
    if "y_true_ret" in frame and not np.allclose(
        frame.loc[actual.index, "y_true_ret"], actual, rtol=0, atol=1e-10,
    ):
        raise ValueError(f"{name} 附带的实际收益与开盘到开盘标签不符。")
    return forecast


def forecast_metrics(forecast, actual):
    scored = forecast.loc[actual.index]
    return {
        "scored_rows": len(scored),
        "rmse_trade": float(np.sqrt(np.mean((scored - actual) ** 2))),
        "rmse_zero_trade": float(np.sqrt(np.mean(actual ** 2))),
        "direction_accuracy": float((np.sign(scored) == np.sign(actual)).mean()),
    }


def sign_policy(_history, prediction, _account):
    return float(prediction > 0)


def target_policy(_history, target, _account):
    return target


def compare(prices_path, files, start, end, output, config_path):
    prices = read_dated_csv(prices_path)
    if start >= end:
        raise ValueError("回测开始日期必须早于结束日期。")
    labels = labels_for(prices.loc[start:end])
    days = labels.index
    if len(days) < 3 or days[0] != start or days[-1] != end:
        raise ValueError("开始和结束必须是行情中的交易日，且区间至少含 3 个交易日。")
    forecasts = {
        name: forecast_from(read_dated_csv(path), labels, name) for name, path in files.items()
    }
    shared_dates = next(iter(forecasts.values())).index
    if any(not predictions.index.equals(shared_dates) for predictions in forecasts.values()):
        raise ValueError("被比较模型的信号日期必须完全一致。")
    config, _ = load_frozen_config(config_path)
    actual = labels.actual.dropna()
    strategies = []
    for name, forecast in forecasts.items():
        scoring = forecast_metrics(forecast, actual)
        strategies.append((name, "sign", forecast, sign_policy, scoring))
        strategies.append((name, "frozen", forecast, CostAwareStrategy(config), scoring))
    for name, target in benchmark_weights(prices, Config()).items():
        strategies.append(("benchmark", name, target.loc[days[:-1]], target_policy, {}))

    summaries, daily, all_trades = [], [], []
    for name, strategy, predictions, policy, scoring in strategies:
        metrics, equity, trades = run_backtest(prices, predictions, start, end, policy)
        # 换手定义为每笔成交额占该笔成交前资产的比重之和。
        opening_equity = trades.cash_after + trades.units_after * trades.price + trades.total_fee
        summaries.append({
            "model": name, "strategy": strategy, **metrics,
            "mean_close_weight": equity.current_weight.iloc[1:].mean(),
            "cumulative_turnover": (trades.notional / opening_equity).sum(),
            **scoring,
        })
        daily.append(equity.reset_index().assign(model=name, strategy=strategy))
        if not trades.empty:
            all_trades.append(trades.assign(model=name, strategy=strategy))

    summary = pd.DataFrame(summaries)
    baseline = summary.loc[summary.strategy.eq("buy_hold"), "total_return"].iloc[0]
    summary["excess_vs_buy_hold"] = summary.total_return - baseline
    trades = pd.concat(all_trades, ignore_index=True) if all_trades else pd.DataFrame(
        columns=[*TRADE_COLUMNS, "model", "strategy"],
    )
    output.mkdir(parents=True, exist_ok=False)
    export_csv(summary, output / "summary.csv")
    export_csv(pd.concat(daily, ignore_index=True), output / "equity.csv")
    export_csv(trades, output / "trades.csv")
    metadata = {
        "start": start.strftime(DATE_FORMAT),
        "end": end.strftime(DATE_FORMAT),
        "forecast_files": {name: {"filename": path.name, "sha256": checksum(path)} for name, path in files.items()},
        "prices_sha256": checksum(prices_path),
        "config_sha256": checksum(config_path),
        "turnover_definition": "sum of fill notional / pre-fee opening equity",
    }
    (output / "inputs.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(summary[["model", "strategy", "total_return", "max_drawdown", "cumulative_turnover"]].to_string(index=False))


def checksum(path):
    return sha256(path.read_bytes()).hexdigest()


def export_csv(frame, path):
    frame.to_csv(path, encoding="utf-8-sig", date_format=DATE_FORMAT, index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prices", type=Path, default=ROOT / "data/clean_prices.csv")
    subcommands = parser.add_subparsers(dest="command", required=True)
    folds = subcommands.add_parser("folds", help="生成四折的训练、标签和投资区间")
    folds.add_argument("--output", type=Path, required=True)
    folds.add_argument("--feature-recipe", type=Path, default=ROOT / "dataset/revised/preprocessing.json")
    backtest = subcommands.add_parser("compare", help="比较预测 CSV，导出策略成绩表、逐日净值和成交")
    backtest.add_argument("--prediction", action="append", metavar="模型名=CSV", required=True)
    backtest.add_argument("--start", type=pd.Timestamp, required=True)
    backtest.add_argument("--end", type=pd.Timestamp, required=True)
    backtest.add_argument("--output", type=Path, required=True)
    backtest.add_argument("--config", type=Path, default=ROOT / "config/strategy_frozen.json")
    args = parser.parse_args()
    try:
        if args.command == "folds":
            calendar = fold_calendar(read_dated_csv(args.prices), args.feature_recipe)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open("x", encoding="utf-8-sig", newline="") as output:
                export_csv(calendar, output)
            return

        files = {}
        for entry in args.prediction:
            name, _, path = entry.partition("=")
            if not name.strip() or not path or name in files or name == "benchmark":
                raise ValueError("--prediction 应为唯一的 模型名=CSV，且模型名不能为 benchmark。")
            files[name] = Path(path)
        compare(args.prices, files, args.start, args.end, args.output, args.config)
    except (OSError, ValueError, KeyError) as err:
        parser.error(str(err))


if __name__ == "__main__":
    main()
