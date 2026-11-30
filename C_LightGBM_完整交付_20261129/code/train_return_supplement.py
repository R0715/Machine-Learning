"""Recheck ensemble size and time-validated tree capacity under the B-style protocol."""

import argparse
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
import pandas as pd

from lightgbm_native import Booster
from train_ensemble_size import DRAW_GENERATOR, MAX_MODELS, REPEATS, SEED_POOL, seed_pool
from train_return_tuned import (
    DEFAULT_DATA, DEFAULT_PRICES, DEVELOPMENT_END, PRIMARY_START, SEEDS, TEST_END,
    Candidate, Profile, fit_without_future, make_period, market_data, predict_seed, rank_key, score, single,
)
from train_small_sample import capacity_params, select_capacity


def size_sweep(primary, seeds, profile):
    forecasts = np.array([predict_seed(primary, 'plain', profile, seed)[0] for seed in seeds])
    rng = np.random.default_rng(DRAW_GENERATOR)
    orders = [np.arange(len(seeds)), *(rng.permutation(len(seeds)) for _ in range(REPEATS))]
    fixed = {}
    records = []
    for order_id, order in enumerate(orders):
        cumulative = np.cumsum(forecasts[order[:MAX_MODELS]], axis=0)
        for size, prediction in enumerate(cumulative, start=1):
            result = score(primary, prediction / size)
            records.append({'seed_order': order_id, 'models': size, **result})
            if order_id == 0:
                fixed[size] = result
    trials = pd.DataFrame(records)
    random_orders = trials.loc[trials.seed_order > 0].groupby('models')
    sensitivity = random_orders.annualized_return.agg(['mean', 'median'])
    sensitivity['p10'] = random_orders.annualized_return.quantile(.1)
    sensitivity['p90'] = random_orders.annualized_return.quantile(.9)
    sensitivity['pass_rate'] = random_orders.passes.mean()
    summary = pd.DataFrame.from_dict(fixed, orient='index').add_prefix('fixed_').join(
        sensitivity.add_prefix('random_')).rename_axis('models')
    return fixed, trials, summary


@lru_cache(maxsize=None)
def capacity(period, window):
    train, x, evaluation, _, _ = period.matrices(window)
    unscaled = period.features.loc[train.index, period.columns]
    depth, rounds = select_capacity(unscaled, train)
    predictions = []
    for seed in SEEDS[:3]:
        params = capacity_params(len(train), depth) | {'seed': seed}
        with Booster(x, train.target.to_numpy(), None, params, rounds) as model:
            predictions.append(model.predict(evaluation))
    return score(period, np.mean(predictions, axis=0)) | {'depth': depth, 'rounds': rounds}


def matched_weights(out, period_for):
    selection = json.loads((out/'frozen_selection.json').read_text(encoding='utf-8'))
    ddg = next(row for row in selection['nominees'] if row['family'] == 'ddg')
    plan = tuple((Profile(**configuration), count) for configuration, count in ddg['profiles'])
    unweighted = Candidate('plain', plan)
    reference = pd.read_csv(out/'finalists.csv').set_index('family').loc['ddg']
    seeds = [(profile, seed) for profile, count in plan for seed in SEEDS[:count]]
    first_predictions = [predict_seed(period_for('primary'), 'plain', profile, seed)[0] for profile, seed in seeds]
    rows = []
    keys = ('total_return', 'annualized_return', 'max_drawdown', 'rmse')
    for period_name in ('primary', 'bearish', 'test'):
        period = period_for(period_name)
        prediction = (np.mean(first_predictions, axis=0) if period_name == 'primary'
                      else fit_without_future(period, unweighted)[0])
        control_metrics = score(period, prediction)
        weighted_metrics = {key: reference[f'{period_name}_{key}'] for key in keys}
        rows.append({'period': period_name, 'candidate': ddg['name'], 'training_weights': 'state_prediction',
                     **weighted_metrics})
        rows.append({'period': period_name, 'candidate': unweighted.name, 'training_weights': 'uniform',
                     **{key: control_metrics[key] for key in keys}})
    pd.DataFrame(rows).to_csv(out/'matched_config_ablation.csv', index=False, encoding='utf-8-sig')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=DEFAULT_DATA)
    parser.add_argument('--prices', type=Path, default=DEFAULT_PRICES)
    parser.add_argument('--out', type=Path, default=Path(__file__).resolve().parent/'按B方法重新调参')
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    prices, features, columns, labels, allowed = market_data(args.data, args.prices)

    @lru_cache(maxsize=None)
    def period_for(name):
        dates = {'primary': (PRIMARY_START, DEVELOPMENT_END), 'bearish': ('2022-01-01', '2022-12-31'),
                 'test': (DEVELOPMENT_END, TEST_END)}
        return make_period(prices, features, columns, labels, allowed, *dates[name], name)

    profile = Profile('child40')
    seeds = tuple(dict.fromkeys([*SEEDS, *seed_pool()]))[:SEED_POOL]
    print(f'Ensemble sweep: {len(seeds)} seeds, sizes 1–{MAX_MODELS}', flush=True)
    fixed, trials, summary = size_sweep(period_for('primary'), seeds, profile)
    trials.to_csv(out/'ensemble_size_trials.csv', index=False, encoding='utf-8-sig')
    summary.to_csv(out/'ensemble_size_summary.csv', encoding='utf-8-sig')
    fixed_best = max(range(2, MAX_MODELS+1), key=lambda size: rank_key(fixed[size]))
    sensitivity_best = int(summary.loc[2:, 'random_mean'].idxmax())

    print('Adaptive tree capacity: full, 1008 and 504 training rows', flush=True)
    capacity_primary = {window: capacity(period_for('primary'), window) for window in (0, 1008, 504)}
    window_best = max(capacity_primary, key=lambda window: rank_key(capacity_primary[window]))
    pd.DataFrame.from_dict(capacity_primary, orient='index').rename_axis('window').to_csv(
        out/'adaptive_capacity_search.csv', encoding='utf-8-sig')

    contenders = {f'plain_child40_x{size}': (size, fixed[size])
                  for size in sorted({2, 3, 5, 7, fixed_best, sensitivity_best})}
    capacity_name = f'adaptive_capacity_{window_best or "full"}'
    contenders[capacity_name] = (None, capacity_primary[window_best])

    def evaluate(name, size, period):
        if name == capacity_name:
            return capacity(period, window_best)
        predictions, rounds = fit_without_future(period, single('plain', profile, size), seeds=seeds)
        return score(period, predictions) | {'rounds_by_seed': json.dumps(rounds)}

    bearish = {name: evaluate(name, size, period_for('bearish')) for name, (size, _) in contenders.items()}
    incumbent = 'plain_child40_x3'
    eligible = {
        name: bool(primary['passes']
                   and primary['annualized_return'] >= fixed[3]['annualized_return']-.02
                   and bearish[name]['annualized_return'] > bearish[incumbent]['annualized_return'])
        for name, (_, primary) in contenders.items()
    }
    capacity_selection = {'window': window_best, 'depth': capacity_primary[window_best]['depth'],
                          'rounds': capacity_primary[window_best]['rounds']}
    freeze = {'fixed_order': seeds, 'fixed_best_ensemble_size': fixed_best,
              'highest_mean_size_over_64_seed_orders': sensitivity_best, 'adaptive_capacity': capacity_selection,
              'diagnostic_fixed_sizes': list(contenders), 'passes_two_window_rule': eligible}
    (out/'supplemental_freeze.json').write_text(json.dumps(freeze, indent=2), encoding='utf-8')

    records = []
    for name, (size, primary) in contenders.items():
        print(f'Frozen supplemental retrospective evaluation: {name}', flush=True)
        result = {'candidate': name, 'passes_two_window_rule': eligible[name]}
        for section, metrics in (('primary', primary), ('bearish', bearish[name]),
                                 ('test', evaluate(name, size, period_for('test')))):
            result.update({f'{section}_{key}': value for key, value in metrics.items()})
        records.append(result)
    pd.DataFrame(records).to_csv(out/'supplemental.csv', index=False, encoding='utf-8-sig')
    print('Matched-config comparison: state-prediction vs uniform training weights', flush=True)
    matched_weights(out, period_for)


if __name__ == '__main__':
    main()
