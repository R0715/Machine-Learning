"""Measure ensemble size and seed sensitivity on held-out history before the final test."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from train_experiment import (
    DEFAULT_DATA, DEFAULT_PRICES, FEE, FOLD_STARTS, REFIT_DAYS, SEEDS,
    fit_model, load_data, simulate_returns,
)


MAX_MODELS = 30
SEED_POOL = 60
REPEATS = 64
SEED_GENERATOR = 902611
DRAW_GENERATOR = 681042


def seed_pool():
    rng = np.random.default_rng(SEED_GENERATOR)
    extras = rng.choice(1_000_000, size=SEED_POOL, replace=False)
    new_seeds = [int(seed) for seed in extras if seed not in SEEDS]
    return [*SEEDS, *new_seeds][:SEED_POOL]


def forecast_bank(history, columns, targets, seeds):
    by_fold = []
    audits = []
    for fold, (start, stop) in enumerate(zip(FOLD_STARTS, FOLD_STARTS[1:]), start=1):
        validation = targets[(targets.index >= start) & (targets.index < stop) & (targets.label_end < stop)]
        assert np.array_equal(validation.label_end.iloc[:-1], validation.target_start.iloc[1:])
        print(f'Fold {fold}: {len(validation)} signals, training {len(seeds)} seeds per block', flush=True)
        chunks = []
        for offset in range(0, len(validation), REFIT_DAYS):
            block = validation.iloc[offset:offset + REFIT_DAYS]
            cutoff = block.index[0]
            train = targets[(targets.index < cutoff) & (targets.label_end < cutoff)]
            assert train.label_end.max() < cutoff
            fit_x = history.loc[train.index, columns]
            mean = fit_x.mean()
            scale = fit_x.std(ddof=0).clip(lower=1e-8)
            x = ((fit_x - mean) / scale).to_numpy()
            x_eval = ((history.loc[block.index, columns] - mean) / scale).to_numpy()
            y = train.target.to_numpy()
            weights = np.ones(len(y))
            predictions = {}
            for seed in seeds:
                with fit_model(x, y, weights, False, seed) as booster:
                    predictions[f'seed_{seed}'] = booster.predict(x_eval)
            chunks.append(pd.DataFrame(predictions, index=block.index))
            audits.append({'fold': fold, 'first_signal': cutoff, 'last_signal': block.index[-1],
                           'latest_training_label_end': train.label_end.max(), 'training_rows': len(train)})
        bank = pd.concat(chunks)
        assert bank.index.equals(validation.index)
        by_fold.append(validation[['target', 'label_end']].assign(fold=fold).join(bank))
    return pd.concat(by_fold), pd.DataFrame(audits)


def evaluate(bank, seeds):
    values = bank[[f'seed_{s}' for s in seeds]].to_numpy()
    r = bank.target.to_numpy()
    folds = {k: bank.fold.to_numpy() == k for k in bank.fold.unique()}
    rng = np.random.default_rng(DRAW_GENERATOR)
    orders = [np.arange(SEED_POOL), *(rng.permutation(SEED_POOL) for _ in range(REPEATS))]
    trials, fold_results = [], []
    for order_number, order in enumerate(orders):
        estimates = np.cumsum(values[:, order[:MAX_MODELS]], axis=1) / np.arange(1, MAX_MODELS + 1)
        for count, prediction in enumerate(estimates.T, start=1):
            strategy = (prediction > 0).astype(float)
            performances = [simulate_returns(r[mask], strategy[mask], FEE) for mask in folds.values()]
            returns, drawdown, turnover = np.asarray(performances).T
            trial = {'seed_order': order_number, 'models': count, 'return': returns.mean(),
                     'mean_drawdown': drawdown.mean(), 'worst_drawdown': drawdown.max(),
                     'mean_turnover': turnover.mean(), 'mae': np.abs(r - prediction).mean()}
            trials.append(trial)
            if order_number == 0:
                for fold, ret, mdd in zip(folds, returns, drawdown):
                    fold_results.append({'models': count, 'fold': fold, 'return': ret, 'drawdown': mdd})
    trials = pd.DataFrame(trials)
    records = []
    for count, group in trials.groupby('models', sort=True):
        fixed = group.loc[group.seed_order.eq(0)].iloc[0]
        random = group.loc[group.seed_order.ne(0)]
        records.append({'models': count, 'fixed_return': fixed['return'], 'fixed_drawdown': fixed.mean_drawdown,
                        'seed_mean_return': random['return'].mean(), 'seed_median_return': random['return'].median(),
                        'seed_return_p10': random['return'].quantile(0.10), 'seed_return_p90': random['return'].quantile(0.90),
                        'seed_mean_drawdown': random.mean_drawdown.mean(), 'seed_mean_mae': random.mae.mean()})
    return pd.DataFrame(records), trials, pd.DataFrame(fold_results), orders


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=DEFAULT_DATA)
    parser.add_argument('--prices', type=Path, default=DEFAULT_PRICES)
    parser.add_argument('--out', type=Path, default=Path(__file__).resolve().parent / '模型数量实验')
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    history, columns, targets = load_data(args.data, args.prices)
    seeds = seed_pool()
    bank, audit = forecast_bank(history, columns, targets['open_to_open'], seeds)
    summary, trials, folds, orders = evaluate(bank, seeds)
    for name, frame in (('summary', summary), ('seed_trials', trials), ('fixed_order_folds', folds),
                        ('training_audit', audit), ('forecasts_by_seed', bank.reset_index())):
        frame.to_csv(out / f'{name}.csv', index=False, encoding='utf-8-sig')
    config = {'fixed_order': seeds, 'random_orders': [[seeds[i] for i in order[:MAX_MODELS]] for order in orders[1:]],
              'max_models': MAX_MODELS, 'repeated_orders': REPEATS, 'fold_starts': FOLD_STARTS,
              'training_window': 'all prior eligible observations', 'refit_days': REFIT_DAYS, 'fee_one_way': FEE}
    (out / 'experiment_config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
    print(f'Results written to {out}', flush=True)


if __name__ == '__main__':
    main()
