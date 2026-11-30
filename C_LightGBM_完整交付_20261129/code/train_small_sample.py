"""Compare constrained models on the coursework's pre-test time folds."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from lightgbm_native import Booster
from train_experiment import (
    DEFAULT_DATA, DEFAULT_PRICES, FEE, FOLD_STARTS, PARAMS, REFIT_DAYS, SEEDS,
    load_data, ridge_coefficients, run_variant, score, simulate_returns,
)


WINDOWS = {'full': None, 'last_1008': 1008, 'last_504': 504}
SHALLOW_ROUNDS = 32
CORRECTION_STRENGTH = 0.5
RIDGE_PENALTY_PER_ROW = 5000 / 3224
INNER_ROUNDS = (4, 8, 16, 32, 64)
INNER_BLOCKS = 3


def shallow_params(n_rows, depth):
    return PARAMS | {'seed': SEEDS[0], 'max_depth': depth, 'num_leaves': 2 if depth == 1 else 3,
                     'min_data_in_leaf': max(32, min(120, math.ceil(0.05 * n_rows))),
                     'learning_rate': 0.03, 'lambda_l2': 10,
                     'bagging_fraction': 1.0, 'bagging_freq': 0, 'feature_fraction': 1.0}


def capacity_params(n_rows, depth):
    if depth in (1, 2):
        return shallow_params(n_rows, depth)
    return PARAMS | {'seed': SEEDS[0]}


def select_capacity(train_x, labels):
    """Estimate model size from 3 prior, nonoverlapping validation blocks."""
    candidates = {(depth, rounds): [] for depth in (1, 2, 3) for rounds in INNER_ROUNDS}
    first = len(labels) - INNER_BLOCKS * REFIT_DAYS
    assert first >= 250
    for offset in range(first, len(labels), REFIT_DAYS):
        valid = labels.iloc[offset:offset + REFIT_DAYS]
        inner_train = labels[(labels.index < valid.index[0]) & (labels.label_end < valid.index[0])]
        assert inner_train.label_end.max() < valid.index[0]
        x = train_x.loc[inner_train.index]
        center, scale = x.mean(), x.std(ddof=0).clip(lower=1e-8)
        historical = ((x - center) / scale).to_numpy()
        evaluation = ((train_x.loc[valid.index] - center) / scale).to_numpy()
        answers = valid.target.to_numpy()
        for depth in (1, 2, 3):
            with Booster(historical, inner_train.target.to_numpy(), None,
                         capacity_params(len(inner_train), depth), max(INNER_ROUNDS)) as model:
                for rounds in INNER_ROUNDS:
                    estimate = model.predict(evaluation, min(rounds, model.rounds))
                    candidates[depth, rounds].append(float(np.abs(answers - estimate).mean()))
    best = min(candidates, key=lambda choice: np.mean(candidates[choice]))
    # Use paired block differences so a volatile period affects both choices equally.
    near_best = []
    for choice, errors in candidates.items():
        differences = np.asarray(errors) - candidates[best]
        if differences.mean() <= differences.std(ddof=1) / np.sqrt(len(differences)) + 1e-12:
            near_best.append(choice)
    leaf_limit = {1: 2, 2: 3, 3: 7}
    selection = min(near_best, key=lambda choice: (leaf_limit[choice[0]] * choice[1], *choice))
    return selection


def predict_models(train_x, labels, eval_x, snapshot=None):
    center = train_x.mean(axis=0)
    scale = train_x.std(axis=0, ddof=0).clip(lower=1e-8)
    x = ((train_x - center) / scale).to_numpy()
    evaluation = ((eval_x - center) / scale).to_numpy()
    y = labels.target.to_numpy()
    weights = np.ones(len(y))
    predictions = {'zero': np.zeros(len(evaluation))}
    for name, ensemble in (('plain_lgbm', 'single'), ('plain_3_average', 'seeds')):
        predictions[name], _, _ = run_variant(x, y, evaluation, weights, False, ensemble, None)

    intercept, slopes = ridge_coefficients(x, y, penalty=RIDGE_PENALTY_PER_ROW * len(y))
    ridge = intercept + evaluation @ slopes
    predictions['ridge'] = ridge
    for depth, name in ((1, 'stumps'), (2, 'shallow_lgbm')):
        with Booster(x, y, None, shallow_params(len(y), depth), SHALLOW_ROUNDS) as tree:
            predictions[name] = tree.predict(evaluation)
            if snapshot is not None:
                tree.save(snapshot / f'{name}.txt')

    depth, rounds = select_capacity(train_x, labels)
    with Booster(x, y, None, capacity_params(len(y), depth), rounds) as tuned:
        predictions['capacity_selected_lgbm'] = tuned.predict(evaluation)
        if snapshot is not None:
            tuned.save(snapshot / 'capacity_selected_lgbm.txt')

    residuals = y - (intercept + x @ slopes)
    with Booster(x, residuals, None, shallow_params(len(y), depth=2), SHALLOW_ROUNDS) as tree:
        correction = tree.predict(evaluation)
        if snapshot is not None:
            tree.save(snapshot / 'ridge_residual_tree.txt')
            details = {'features': train_x.columns.tolist(), 'mean': center.tolist(), 'scale': scale.tolist(),
                       'ridge_intercept': float(intercept), 'ridge_slopes': slopes.tolist(),
                       'residual_multiplier': CORRECTION_STRENGTH, 'train_rows': len(y),
                       'selected_lightgbm_depth': depth, 'selected_lightgbm_rounds': rounds,
                       'first_train_date': str(train_x.index[0].date()), 'last_train_date': str(train_x.index[-1].date()),
                       'first_signal': str(eval_x.index[0].date()), 'last_signal': str(eval_x.index[-1].date())}
            (snapshot / 'inference.json').write_text(json.dumps(details, indent=2), encoding='utf-8')
    predictions['ridge_half_correction'] = ridge + CORRECTION_STRENGTH * correction
    predictions['ridge_full_correction'] = ridge + correction
    return predictions, (depth, rounds)


def aggregate(fold_results):
    summary = []
    for (task, window, model), group in fold_results.groupby(['task', 'window', 'model'], sort=False):
        rows = group.rows.to_numpy()
        record = {'task': task, 'window': window, 'model': model, 'rows': int(rows.sum()), 'folds': len(group)}
        for key in ('mae', 'sign_accuracy', 'close_mae_points'):
            if group[key].notna().all():
                record[key] = np.average(group[key], weights=rows)
        if group.rmse.notna().all():
            record['rmse'] = np.sqrt(np.average(group.rmse**2, weights=rows))
        if task == 'open_to_open':
            for key in ('strategy_return_5bp', 'strategy_max_drawdown_5bp', 'strategy_return_0bp', 'two_way_turnover'):
                record[f'mean_{key}'] = group[key].mean()
            record['worst_drawdown_5bp'] = group.strategy_max_drawdown_5bp.max()
        summary.append(record)
    return pd.DataFrame(summary)


def experiment(history, columns, tasks, output):
    folds, daily, audit = [], [], []
    for task, targets in tasks.items():
        for fold, (start, stop) in enumerate(zip(FOLD_STARTS, FOLD_STARTS[1:]), start=1):
            # A label may only count once its entire forecast interval has occurred.
            validation = targets[(targets.index >= start) & (targets.index < stop) & (targets.label_end < stop)]
            assert len(validation) >= 100
            if task == 'open_to_open':
                assert np.array_equal(validation.label_end.iloc[:-1], validation.target_start.iloc[1:])
            print(f'{task} / fold {fold} / {len(validation)} predictions', flush=True)

            for window, maximum in WINDOWS.items():
                blocks = []
                for offset in range(0, len(validation), REFIT_DAYS):
                    block = validation.iloc[offset:offset + REFIT_DAYS]
                    cutoff = block.index[0]
                    train = targets[(targets.index < cutoff) & (targets.label_end < cutoff)]
                    if maximum is not None:
                        train = train.tail(maximum)
                        assert len(train) == maximum
                    assert train.label_end.max() < cutoff
                    x = history.loc[train.index, columns]
                    x_next = history.loc[block.index, columns]
                    snapshot = None
                    if fold == len(FOLD_STARTS)-1 and offset + len(block) == len(validation):
                        snapshot = output / 'model_snapshot' / task / window
                        snapshot.mkdir(parents=True, exist_ok=True)
                    values, capacity = predict_models(x, train, x_next, snapshot)
                    blocks.append(pd.DataFrame(values, index=block.index))
                    audit.append({'task': task, 'fold': fold, 'window': window,
                                  'first_signal': cutoff, 'last_signal': block.index[-1],
                                  'train_rows': len(train), 'first_train_date': train.index[0],
                                  'last_train_date': train.index[-1], 'latest_training_label_end': train.label_end.max(),
                                  'min_data_in_leaf': shallow_params(len(train), 2)['min_data_in_leaf'],
                                  'selected_depth': capacity[0], 'selected_rounds': capacity[1]})
                predictions = pd.concat(blocks)
                assert predictions.index.equals(validation.index) and np.isfinite(predictions.to_numpy()).all()
                for model, prediction in predictions.items():
                    folds.append({'task': task, 'window': window, 'model': model, 'fold': fold,
                                  **score(validation, prediction.to_numpy(), task)})
                    daily.append(validation.assign(task=task, window=window, model=model, fold=fold,
                                                   prediction=prediction).reset_index())
                if task == 'open_to_open':
                    target = validation.target.to_numpy()
                    hold = np.ones(len(target))
                    ret, drawdown, turn = simulate_returns(target, hold, FEE)
                    folds.append({'task': task, 'window': window, 'model': 'buy_hold', 'fold': fold, 'rows': len(target),
                                  'strategy_return_5bp': ret, 'strategy_max_drawdown_5bp': drawdown,
                                  'strategy_return_0bp': simulate_returns(target, hold, 0)[0], 'two_way_turnover': turn})

    folds = pd.DataFrame(folds)
    daily = pd.concat(daily, ignore_index=True)
    assert not daily.duplicated(['task', 'window', 'model', 'date']).any()
    for name, frame in [('summary', aggregate(folds)), ('fold_metrics', folds),
                        ('validation_predictions', daily), ('training_audit', pd.DataFrame(audit))]:
        frame.to_csv(output / f'{name}.csv', index=False, encoding='utf-8-sig')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=DEFAULT_DATA)
    parser.add_argument('--prices', type=Path, default=DEFAULT_PRICES)
    parser.add_argument('--out', type=Path, default=Path(__file__).resolve().parent / '小样本实验')
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    experiment(*load_data(args.data, args.prices), out)
    config = {'fold_starts': FOLD_STARTS, 'refit_days': REFIT_DAYS, 'training_windows': WINDOWS,
              'shallow_rounds': SHALLOW_ROUNDS, 'shallow_params_example_504': shallow_params(504, 2),
              'shallow_params_example_1008': shallow_params(1008, 2), 'ridge_penalty_per_row': RIDGE_PENALTY_PER_ROW,
              'inner_validation_blocks': INNER_BLOCKS, 'inner_round_candidates': INNER_ROUNDS,
              'ridge_residual_multiplier': CORRECTION_STRENGTH, 'fee_one_way': FEE}
    (out / 'experiment_config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
    print(f'Results written to {out}', flush=True)


if __name__ == '__main__':
    main()
