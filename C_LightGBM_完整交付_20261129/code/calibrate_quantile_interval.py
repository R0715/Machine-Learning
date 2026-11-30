"""Evaluate a CQR interval around the frozen quantile LightGBM family."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from train_return_tuned import (
    DEFAULT_DATA, DEFAULT_PRICES, DEVELOPMENT_END, PRIMARY_START, SEEDS, TEST_END,
    Period, Profile, make_period, market_data, predict_seed,
)


ALPHA = .20


def quantiles(period, plan, fitted_rounds):
    bounds = []
    for k, q in enumerate((ALPHA/2, 1-ALPHA/2)):
        predictions = []
        for profile, count in plan:
            for seed in SEEDS[:count]:
                pred, _ = predict_seed(period, 'quantile_interval', profile, seed,
                                       rounds=fitted_rounds[k, profile, seed], quantile=q)
                predictions.append(pred)
        bounds.append(np.mean(predictions, axis=0))
    return np.sort(np.asarray(bounds), axis=0)


def calibrate(prices, features, columns, period, plan):
    calibration = period.train.tail(126)
    proper = period.train.loc[period.train.label_end < calibration.index[0]]
    early_stop = proper.tail(63)
    earlier_train = proper.loc[proper.label_end < early_stop.index[0]]
    earlier = Period(prices, features, columns, earlier_train, early_stop)
    valid = Period(prices, features, columns, proper, calibration)
    evaluation = Period(prices, features, columns, proper, period.validation)
    fitted_rounds = {}
    for k, q in enumerate((ALPHA/2, 1-ALPHA/2)):
        for profile, count in plan:
            for seed in SEEDS[:count]:
                _, steps = predict_seed(earlier, 'quantile_interval', profile, seed, quantile=q)
                fitted_rounds[k, profile, seed] = steps
    low, high = quantiles(valid, plan, fitted_rounds)
    y = calibration.target.to_numpy()
    errors = np.maximum(low-y, y-high)
    order = min(len(errors), math.ceil((len(errors)+1)*(1-ALPHA)))
    delta = np.partition(errors, order-1)[order-1]
    low, high = quantiles(evaluation, plan, fitted_rounds)
    # A negative calibration correction can collapse a very narrow interval.
    adjustment = np.maximum(delta, -(high-low)/2)
    actual = evaluation.validation.target.to_numpy()
    adjusted_low, adjusted_high = low-adjustment, high+adjustment
    report = {'rows': len(actual), 'calibration_rows': len(calibration), 'correction': float(delta),
              'raw_coverage': ((low<=actual)&(actual<=high)).mean(), 'raw_width': (high-low).mean(),
              'adjusted_coverage': ((adjusted_low<=actual)&(actual<=adjusted_high)).mean(),
              'adjusted_width': (adjusted_high-adjusted_low).mean(),
              'calibration_latest_label': str(calibration.label_end.max().date())}
    daily = period.validation.assign(lower_raw=low, upper_raw=high, lower=adjusted_low, upper=adjusted_high)
    return report, daily


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=DEFAULT_DATA)
    parser.add_argument('--prices', type=Path, default=DEFAULT_PRICES)
    parser.add_argument('--out', type=Path, default=Path(__file__).resolve().parent/'按B方法重新调参')
    args = parser.parse_args()
    frozen = json.loads((args.out/'frozen_selection.json').read_text(encoding='utf-8'))
    item = next(nominee for nominee in frozen['nominees'] if nominee['family']=='quantile_interval')
    plan = tuple((Profile(**profile), count) for profile,count in item['profiles'])
    prices, features, columns, labels, allowed = market_data(args.data, args.prices)
    results, predictions = [], []
    for name, start, end, part in [('2022', '2022-01-01', '2022-12-31', 'bearish'),
                                   ('primary', PRIMARY_START, DEVELOPMENT_END, 'primary'),
                                   ('retrospective', DEVELOPMENT_END, TEST_END, 'test')]:
        period = make_period(prices, features, columns, labels, allowed, start, end, part)
        report, daily = calibrate(prices, features, columns, period, plan)
        results.append({'period': name, 'parameters': item['name'], 'nominal': 1-ALPHA, **report})
        predictions.append(daily.assign(period=name).reset_index())
    pd.DataFrame(results).to_csv(args.out/'interval_check.csv', index=False, encoding='utf-8-sig')
    pd.concat(predictions).to_csv(args.out/'interval_predictions.csv', index=False, encoding='utf-8-sig')
    print(pd.DataFrame(results).to_string(index=False))


if __name__ == '__main__':
    main()
