"""Train and score the paper-inspired variants on pre-test ChiNext data."""

import argparse
from collections import defaultdict
import hashlib
from itertools import product
import json
from pathlib import Path

import numpy as np
import pandas as pd

from lightgbm_native import Booster


FOLD_STARTS = ('2022-01-01', '2023-01-01', '2024-01-01', '2024-10-11', '2025-10-10')
REFIT_DAYS = 63
ROUNDS = 64
STATE_COLUMNS = ('ret_20', 'ret_vol_20', 'volume_rel_20')
SEEDS = (42, 146, 253)
FEE = 0.0005
ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA = ROOT / 'work/a_stage2_review_20261120/received'
DEFAULT_PRICES = ROOT / 'work/a_stage1_review_20261118/received/第一阶段/outputs/tables/clean_prices.csv'
PARAMS = dict(objective='regression', boosting_type='gbdt', device_type='cpu', force_col_wise='true',
              deterministic='true', num_threads=1, learning_rate=0.05, max_depth=3, num_leaves=7,
              min_data_in_leaf=60, bagging_fraction=0.8, bagging_freq=1, feature_fraction=0.8,
              lambda_l2=1, verbosity=-1)


def read(path, **kwargs):
    return pd.read_csv(path, index_col='date', parse_dates=['date'], encoding='utf-8-sig', **kwargs)


def load_data(directory, price_path):
    columns = json.loads((directory / 'preprocessing.json').read_text(encoding='utf-8'))['lightgbm_columns']
    # Truncate the market history before calculating any forward references.
    end = pd.Timestamp(FOLD_STARTS[-1])
    history = read(directory / 'history/features_history.csv', usecols=['date', *columns]).loc[lambda df: df.index < end]
    prices = read(price_path, usecols=['date', 'open', 'close']).loc[lambda df: df.index < end]
    assert history.index[-1] == prices.index[-1] and history.index.equals(prices.index)
    calendar = prices.index.to_series()
    dates = {'close_to_close': calendar.shift(-1), 'open_to_open': calendar.shift(-2)}
    truth = {'close_to_close': prices.close.shift(-1) / prices.close - 1,
             'open_to_open': prices.open.shift(-2) / prices.open.shift(-1) - 1}
    tasks = {}
    for task, filenames, field in (
        ('close_to_close', ('train/y_train.csv', 'val/y_val.csv'), 'y_true_ret'),
        ('open_to_open', ('train/y_trade.csv', 'val/y_trade.csv'), 'label_trade_ret'),
    ):
        official = pd.concat([read(directory / filename) for filename in filenames])
        official = official.loc[dates[task].reindex(official.index).notna()]
        assert official.index.is_monotonic_increasing and official.index.is_unique
        np.testing.assert_allclose(official[field], truth[task].loc[official.index], atol=1e-12)
        if task == 'open_to_open':
            assert pd.to_datetime(official.return_end_date).equals(dates[task].loc[official.index].rename('return_end_date'))
            assert pd.to_datetime(official.return_start_date).equals(calendar.shift(-1).loc[official.index].rename('return_start_date'))
        frame = pd.DataFrame({'target': official[field], 'label_end': dates[task],
                              'target_start': calendar.shift(-1), 'close': prices.close}).loc[official.index]
        assert np.isfinite(history.loc[frame.index, columns]).all().all()
        tasks[task] = frame
    return history, columns, tasks


def ridge_coefficients(x, y, penalty):
    centered = x - x.mean(axis=0)
    slopes = np.linalg.solve(centered.T @ centered + penalty * np.eye(x.shape[1]), centered.T @ (y - y.mean(axis=0)))
    return y.mean(axis=0) - x.mean(axis=0) @ slopes, slopes


def normalize_weights(values):
    values = np.asarray(values, dtype=float)
    return values / values.mean()


def state_weights(history_subset, train_dates):
    """Forecast next-block feature distribution from past block transitions."""
    states = history_subset.loc[:, list(STATE_COLUMNS)].dropna().copy()
    for name in ('ret_vol_20', 'volume_rel_20'):
        offset = 0.0 if name == 'ret_vol_20' else 1.0
        states[name] = np.log(np.maximum(states[name] + offset, 1e-5))
    scale = states.std(ddof=0).clip(lower=1e-8)
    z = ((states - states.mean()) / scale).clip(-5, 5)
    values = z.to_numpy()
    count = len(values) // REFIT_DAYS
    assert count >= 12
    blocks = values[-count * REFIT_DAYS:].reshape(count, REFIT_DAYS, z.shape[1])
    summaries = np.c_[blocks.mean(axis=1), np.log(blocks.std(axis=1).clip(0.2, 5))]
    predictors = np.c_[summaries[1:], summaries[1:] - summaries[:-1]]
    intercept, slope = ridge_coefficients(predictors[:-1], summaries[2:], penalty=12.0)
    predicted = intercept + predictors[-1] @ slope
    train = z.loc[train_dates].to_numpy()
    source_mean, source_std = train.mean(axis=0), train.std(axis=0).clip(0.2, 5)

    def weights(summary):
        target_mean, target_log_std = np.split(summary, 2)
        target_mean = target_mean.clip(-2.0, 2.0)
        target_std = np.exp(target_log_std.clip(np.log(0.30), np.log(3.0)))
        log_ratio = (np.log(source_std / target_std)
                     + 0.5 * ((train - source_mean) / source_std) ** 2
                     - 0.5 * ((train - target_mean) / target_std) ** 2).sum(axis=1)
        return normalize_weights(np.exp(np.clip(0.5 * log_ratio, np.log(0.25), np.log(4.0))))

    return weights(predicted), weights(summaries[-1]), count - 2


def ranks(values):
    return pd.Series(values).rank(pct=True).to_numpy()


def trajectory_weights(model, x, y, previous_predictions):
    """Favor examples that still have errors and improved during training."""
    fractions = (0.12, 0.25, 0.75, 1.0)
    losses = [ranks((y - model.predict(x, max(1, int(model.rounds * f)))) ** 2) for f in fractions]
    progress = np.mean(losses[:2], axis=0) - np.mean(losses[2:], axis=0)
    ensemble_error = ranks((y - previous_predictions) ** 2)
    score = 0.5 * ensemble_error + 0.5 * ranks(progress)
    return normalize_weights(0.65 + 0.7 * ranks(score))


def select_features(x, y, members, seed, n_features):
    rng = np.random.default_rng(seed)
    base = np.mean([m.predict(x[:, cols]) for m, cols in members], axis=0)
    base_error = (y - base) ** 2
    importance = np.empty(x.shape[1])
    # Shift by whole trading weeks; only training rows are used for the shuffle.
    shift = int(rng.integers(4, len(x) // 5 - 4)) * 5
    for column in range(x.shape[1]):
        perturbed = x.copy()
        perturbed[:, column] = np.roll(perturbed[:, column], shift)
        shuffled = np.mean([m.predict(perturbed[:, cols]) for m, cols in members], axis=0)
        increase = (y - shuffled) ** 2 - base_error
        importance[column] = increase.mean() / max(increase.std(), 1e-12)
    return np.sort(np.argsort(-importance, kind='stable')[:n_features])


def fit_model(x, y, weights, linear, seed):
    params = PARAMS | {'seed': seed, 'linear_tree': str(linear).lower()}
    if linear:
        params['linear_lambda'] = 1.0
    return Booster(x, y, weights, params, ROUNDS)


def run_variant(x, y, evaluation, weights, linear, ensemble, snapshot):
    members = []
    predictions, rounds, columns_used = [], [], []
    n_members = 1 if ensemble == 'single' else len(SEEDS)
    try:
        for i, seed in enumerate(SEEDS[:n_members]):
            columns = np.arange(x.shape[1])
            current = weights
            if i and ensemble == 'trajectory':
                previous, previous_columns = members[-1]
                train_ensemble = np.mean([m.predict(x[:, cols]) for m, cols in members], axis=0)
                dynamics = trajectory_weights(previous, x[:, previous_columns], y, train_ensemble)
                current = normalize_weights(np.clip(weights * dynamics, 0.2, 5.0))
                columns = select_features(x, y, members, seed, n_features=14 - 2 * i)
            model = fit_model(x[:, columns], y, current, linear, seed)
            members.append((model, columns))
            predictions.append(model.predict(evaluation[:, columns]))
            rounds.append(model.rounds)
            columns_used.append(columns.tolist())
            if snapshot is not None:
                snapshot.mkdir(parents=True, exist_ok=True)
                model.save(snapshot / f'model_{i+1}.txt')
        if linear and min(rounds) <= 1:
            raise RuntimeError('A linear-tree model stopped before a linear leaf could be trained.')
        return np.mean(predictions, axis=0), rounds, columns_used
    finally:
        for model, _ in members:
            model.close()


def choose_variants(pairs_only=False):
    variants = [('plain_lgbm', 'equal', False, 'single')]
    for drift, linear, ensemble in product((False, True), repeat=3):
        if pairs_only and drift and linear and ensemble:
            continue
        if drift or linear or ensemble:
            parts = [name for enabled, name in ((drift, 'drift'), (linear, 'linear'), (ensemble, 'de')) if enabled]
            variants.append(('_'.join(parts), 'forecast' if drift else 'equal', linear,
                             'trajectory' if ensemble else 'single'))
    variants += [('recent_state', 'persistence', False, 'single'),
                 ('equal_3_models', 'equal', False, 'seeds'),
                 ('drift_linear_3_models', 'forecast', True, 'seeds')]
    if pairs_only:
        variants += [('drift_3_models', 'forecast', False, 'seeds'),
                     ('linear_3_models', 'equal', True, 'seeds')]
    return variants


def simulate_returns(returns, weights, fee):
    changes = np.abs(np.diff(weights, prepend=0.0))
    daily = (1.0 - changes * fee) * (1.0 + weights * returns)
    daily[-1] *= 1.0 - weights[-1] * fee
    curve = np.r_[1.0, np.cumprod(daily)]
    drawdown = 1.0 - curve / np.maximum.accumulate(curve)
    return float(curve[-1] - 1.0), float(drawdown.max()), float(changes.sum() + weights[-1])


def score(frame, prediction, task):
    target = frame.target.to_numpy()
    residual = target - prediction
    result = {'rows': len(target), 'mae': np.mean(np.abs(residual)), 'rmse': np.sqrt(np.mean(residual**2)),
              'sign_accuracy': np.mean(np.sign(target) == np.sign(prediction)) if np.any(prediction) else None}
    if task == 'close_to_close':
        result['close_mae_points'] = np.mean(np.abs(residual * frame.close.to_numpy()))
    if task == 'open_to_open':
        weights = (prediction > 0).astype(float)
        result['strategy_return_5bp'], result['strategy_max_drawdown_5bp'], result['two_way_turnover'] = simulate_returns(target, weights, FEE)
        result['strategy_return_0bp'] = simulate_returns(target, weights, 0.0)[0]
    return result


def experiment(history, columns, tasks, output, variants):
    prediction_rows, metric_rows, diagnostics = [], [], []
    for task, targets in tasks.items():
        for fold, (start, stop) in enumerate(zip(FOLD_STARTS, FOLD_STARTS[1:]), start=1):
            eval_rows = targets.loc[(targets.index >= start) & (targets.index < stop) & (targets.label_end < stop)]
            assert len(eval_rows) >= 100
            if task == 'open_to_open':
                assert np.array_equal(eval_rows.label_end.iloc[:-1], eval_rows.target_start.iloc[1:])
            predictions = defaultdict(list)
            print(f'{task} fold {fold}: {len(eval_rows)} evaluation rows', flush=True)
            for block_start in range(0, len(eval_rows), REFIT_DAYS):
                block = eval_rows.iloc[block_start:block_start+REFIT_DAYS]
                cutoff = block.index[0]
                train = targets.loc[(targets.index < cutoff) & (targets.label_end < cutoff)]
                past = history.loc[history.index < cutoff]
                assert train.label_end.max() < cutoff and past.index[-1] < cutoff <= block.index[-1]
                forecast_weights, persistence_weights, transitions = state_weights(past, train.index)
                weights = {'equal': np.ones(len(train)), 'forecast': forecast_weights, 'persistence': persistence_weights}
                train_x = past.loc[train.index, columns]
                center, scale = train_x.mean(), train_x.std(ddof=0).clip(lower=1e-8)
                x = ((train_x - center) / scale).to_numpy()
                evaluation = ((history.loc[block.index, columns] - center) / scale).to_numpy()
                y = train.target.to_numpy()
                predictions['zero'].append(np.zeros(len(block)))
                intercept, slopes = ridge_coefficients(x, y, penalty=5000)
                predictions['ridge'].append(intercept + evaluation @ slopes)
                for name, weight_type, linear, ensemble in variants:
                    snapshot = None
                    if name == 'drift_linear_de' and fold == len(FOLD_STARTS)-1 and block_start+len(block)==len(eval_rows):
                        snapshot = output / 'model_snapshot' / task
                    sample_weights = weights[weight_type]
                    pred, rounds, members = run_variant(x, y, evaluation, sample_weights, linear, ensemble, snapshot)
                    predictions[name].append(pred)
                    if snapshot is not None:
                        metadata = {'variant': name, 'training_label_cutoff_exclusive': str(cutoff.date()),
                                    'valid_through_signal': str(block.index[-1].date()), 'train_rows': len(train),
                                    'features': columns, 'means': center.tolist(), 'scales': scale.tolist(),
                                    'member_feature_indices': members, 'model_files': [f'model_{i+1}.txt' for i in range(len(rounds))],
                                    'iterations': rounds, 'combination': 'arithmetic_mean'}
                        (snapshot / 'inference.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
                    diagnostics.append({'task': task, 'fold': fold, 'first_signal': str(cutoff.date()),
                                        'last_signal': str(block.index[-1].date()), 'train_rows': len(train),
                                        'latest_training_label_end': str(train.label_end.max().date()),
                                        'latest_state_date': str(past.index[-1].date()), 'state_transitions': transitions,
                                        'variant': name, 'weight_effective_rows': sample_weights.sum()**2 / (sample_weights**2).sum(),
                                        'trees_per_member': '/'.join(map(str, rounds))})
            for name, chunks in predictions.items():
                combined = np.concatenate(chunks)
                metric_rows.append({'task': task, 'fold': fold, 'first_signal': eval_rows.index[0].date(),
                                    'last_signal': eval_rows.index[-1].date(), 'variant': name, **score(eval_rows, combined, task)})
                prediction_rows.append(eval_rows.assign(variant=name, task=task, fold=fold,
                                                        prediction=combined).reset_index())
            if task == 'open_to_open':
                target = eval_rows.target.to_numpy()
                hold = np.ones(len(eval_rows))
                ret, drawdown, turn = simulate_returns(target, hold, FEE)
                metric_rows.append({'task': task, 'fold': fold, 'first_signal': eval_rows.index[0].date(),
                                    'last_signal': eval_rows.index[-1].date(), 'variant': 'buy_hold', 'rows': len(target),
                                    'strategy_return_5bp': ret, 'strategy_max_drawdown_5bp': drawdown,
                                    'two_way_turnover': turn, 'strategy_return_0bp': simulate_returns(target, hold, 0)[0]})
    result = pd.DataFrame(metric_rows)
    pred = pd.concat(prediction_rows, ignore_index=True)
    assert not pred.duplicated(['task', 'variant', 'date']).any()
    aggregates = []
    for (task, name), rows in result.groupby(['task','variant'], sort=False):
        pivot = {'task': task, 'variant': name, 'folds': len(rows), 'rows': rows.rows.sum()}
        if name != 'buy_hold':
            pivot['mae'] = np.average(rows.mae, weights=rows.rows)
            pivot['rmse'] = np.sqrt(np.average(rows.rmse**2, weights=rows.rows))
            pivot['sign_accuracy'] = np.average(rows.sign_accuracy, weights=rows.rows)
            pivot['close_mae_points'] = np.average(rows.close_mae_points, weights=rows.rows)
        if task == 'open_to_open':
            for field in ('strategy_return_5bp', 'strategy_max_drawdown_5bp', 'two_way_turnover', 'strategy_return_0bp'):
                pivot[f'mean_{field}'] = rows[field].mean()
            pivot['worst_fold_drawdown_5bp'] = rows.strategy_max_drawdown_5bp.max()
        aggregates.append(pivot)
    for name, table in [('fold_metrics', result), ('summary', pd.DataFrame(aggregates)),
                        ('validation_predictions', pred), ('training_audit', pd.DataFrame(diagnostics))]:
        table.to_csv(output / f'{name}.csv', index=False, encoding='utf-8-sig')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=DEFAULT_DATA)
    parser.add_argument('--prices', type=Path, default=DEFAULT_PRICES)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--pairs-only', action='store_true', help='Run singles, pairs and matched controls.')
    args = parser.parse_args()
    default_output = Path(__file__).resolve().parent
    if args.pairs_only:
        default_output /= '两两组合'
    output = (args.out or default_output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    inputs = ('preprocessing.json', 'history/features_history.csv', 'train/y_train.csv', 'val/y_val.csv',
              'train/y_trade.csv', 'val/y_trade.csv')
    variants = choose_variants(args.pairs_only)
    metadata = {'lightgbm': '4.6.0', 'numpy': np.__version__, 'pandas': pd.__version__, 'split_edges': FOLD_STARTS,
                'refit_days': REFIT_DAYS, 'trees': ROUNDS, 'base_params': PARAMS, 'weights_state_features': STATE_COLUMNS,
                'model_seeds': SEEDS, 'backtest_fee_one_way': FEE, 'variants': [item[0] for item in variants],
                'input_sha256': {item: hashlib.sha256((args.data / item).read_bytes()).hexdigest() for item in inputs},
                'prices_sha256': hashlib.sha256(args.prices.read_bytes()).hexdigest()}
    experiment(*load_data(args.data, args.prices), output, variants)
    (output / 'experiment_config.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    print(f'Results written to {output}', flush=True)


if __name__ == '__main__':
    main()
