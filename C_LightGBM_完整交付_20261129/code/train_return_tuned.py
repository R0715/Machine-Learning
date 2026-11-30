"""Tune the trade target with the validation procedure described in B's notes."""

import argparse
from dataclasses import asdict, dataclass
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
import pandas as pd

from boyd_proxy import BoydProxy, SETTINGS
from lightgbm_native import Booster
from train_experiment import (
    DEFAULT_DATA, DEFAULT_PRICES, PARAMS, normalize_weights, read, ridge_coefficients,
    select_features, state_weights, trajectory_weights,
)


SEEDS = (42, 43, 44, 45, 46)
PATIENCE = 50
MAX_ROUNDS = 500
WINDOW_ALIGNMENT = 63
PRIMARY_START = '2024-10-11'
DEVELOPMENT_END = '2025-10-10'
TEST_END = '2026-10-23'
FAMILIES = {
    'plain': ('', False, False, 'raw', None),
    'de': ('', False, True, 'raw', None),
    'ddg': ('forecast', False, False, 'raw', None),
    'pl': ('', True, False, 'raw', None),
    'ddg_pl': ('forecast', True, False, 'raw', None),
    'ddg_de': ('forecast', False, True, 'raw', None),
    'pl_de': ('', True, True, 'raw', None),
    'ddg_pl_de': ('forecast', True, True, 'raw', None),
    'state_similarity': ('recent', False, False, 'raw', None),
    'small_shallow': ('', False, False, 'shallow', None),
    'ridge_correction': ('', False, False, 'ridge', None),
    'return_over_volatility': ('', False, False, 'volatility', None),
    'dart': ('', False, False, 'dart', None),
    'quantile_interval': ('', False, False, 'quantile', None),
}


@dataclass(frozen=True)
class Profile:
    name: str
    leaves: int = 15
    depth: int = 4
    child: int = 40
    rate: float = .05
    l2: float = 1.
    column: float = .8
    window: int = 0
    linear_penalty: float = 1.
    extra: float = 1.


def profiles(family):
    if family == 'small_shallow':
        return (Profile('depth1', 2, 1, 60, .03, 10), Profile('depth2', 3, 2, 60, .03, 10),
                Profile('depth2_child100', 3, 2, 100, .03, 10), Profile('depth2_1008', 3, 2, 50, .03, 10, window=1008),
                Profile('depth2_504', 3, 2, 32, .03, 10, window=504))
    if family == 'ridge_correction':
        return (Profile('full_whole', 3, 2, 80, .03, 10), Profile('half_whole', 3, 2, 80, .03, 10, extra=.5),
                Profile('full_1008', 3, 2, 50, .03, 10, window=1008),
                Profile('half_1008', 3, 2, 50, .03, 10, window=1008, extra=.5),
                Profile('full_504', 3, 2, 32, .03, 10, window=504),
                Profile('half_504', 3, 2, 32, .03, 10, window=504, extra=.5))
    if family == 'dart':
        return (Profile('32_trees', extra=32), Profile('64_trees', extra=64),
                Profile('100_trees', extra=100), Profile('64_child60', child=60, extra=64),
                Profile('64_slow', rate=.025, extra=64))
    base = [Profile('child40'), Profile('child50', child=50), Profile('child60', child=60),
            Profile('child80', child=80), Profile('child40_col70', column=.7),
            Profile('child40_l2_5', l2=5.), Profile('child40_slow', rate=.025)]
    if family == 'plain':
        base += [Profile('child20', child=20), Profile('child40_depth3', leaves=7, depth=3),
                 Profile('child40_504', window=504), Profile('child40_1008', window=1008)]
    if FAMILIES[family][1]:
        base += [Profile('child40_leaf_l2_5', linear_penalty=5.)]
    if family == 'return_over_volatility':
        base += [Profile('vol10', extra=10), Profile('vol40', extra=40)]
    return tuple(base)


@dataclass(frozen=True)
class Candidate:
    family: str
    plan: tuple  # (Profile, number of independent seeds for that profile)

    @property
    def name(self):
        return '+'.join(f'{profile.name}x{count}' for profile, count in self.plan)


def single(family, profile, count):
    return Candidate(family, ((profile, count),))


def market_data(folder, price_file):
    recipe = json.loads((folder/'preprocessing.json').read_text(encoding='utf-8'))
    columns = recipe['lightgbm_columns']
    raw = read(price_file, usecols=['date', 'open', 'close']).loc[:TEST_END]
    features = read(folder/'history/features_history.csv', usecols=['date', *columns]).loc[:TEST_END]
    d = raw.index.to_series()
    labels = pd.DataFrame({'target_start': d.shift(-1), 'label_end': d.shift(-2),
                           'target': raw.open.shift(-2)/raw.open.shift(-1)-1})
    supplied = pd.concat([read(folder/'train/y_trade.csv'), read(folder/'val/y_trade.csv')])
    np.testing.assert_allclose(supplied.label_trade_ret, labels.target.loc[supplied.index], atol=1e-12)
    assert labels.label_end.loc[supplied.index].equals(pd.to_datetime(supplied.return_end_date).rename('label_end'))
    first = supplied.index[WINDOW_ALIGNMENT]
    labels = labels.loc[first:].dropna()
    return raw, features, columns, labels, supplied.index


class Period:
    def __init__(self, prices, features, columns, train, validation):
        self.prices, self.features, self.columns = prices, features, columns
        self.train, self.validation = train, validation
        self.cutoff = validation.index[0]
        assert train.label_end.max() < self.cutoff and train.index.max() < self.cutoff
        assert np.isfinite(features.loc[train.index.union(validation.index), columns]).all().all()
        self.strategy = BoydProxy(validation, prices)

    @lru_cache(maxsize=None)
    def matrices(self, window):
        train = self.train.tail(window) if window else self.train
        train_x = self.features.loc[train.index, self.columns]
        mean = train_x.mean()
        scale = train_x.std(ddof=0).clip(lower=1e-8)
        validation_x = self.features.loc[self.validation.index, self.columns]
        return train, ((train_x-mean)/scale).to_numpy(), ((validation_x-mean)/scale).to_numpy(), mean, scale

    @lru_cache(maxsize=None)
    def weights(self, window, kind):
        train, *_ = self.matrices(window)
        if not kind:
            return np.ones(len(train))
        past = self.features.loc[self.features.index < self.cutoff]
        learned, recent, _ = state_weights(past, train.index)
        return learned if kind == 'forecast' else recent

    @lru_cache(maxsize=None)
    def volatility(self, days):
        values = self.prices.open.pct_change().rolling(days).std(ddof=0)
        return values.clip(lower=.003)


def feature_adjustments(period, train, x, validation, variant, profile, quantile):
    y, vy = train.target.to_numpy(), period.validation.target.to_numpy()
    offsets, val_offsets, scales, val_scales = np.zeros_like(y), np.zeros_like(vy), np.ones_like(y), np.ones_like(vy)
    multiplier = 1.
    if variant == 'ridge':
        intercept, coefficients = ridge_coefficients(x, y, penalty=len(y)*5000/3224)
        offsets = intercept + x @ coefficients
        val_offsets = intercept + validation @ coefficients
        multiplier = profile.extra
    if variant == 'volatility':
        vol = period.volatility(int(profile.extra) if profile.extra > 1 else 20)
        scales, val_scales = vol.loc[train.index].to_numpy(), vol.loc[period.validation.index].to_numpy()
    return (y-offsets)/scales, (vy-val_offsets)/val_scales, val_offsets, val_scales, multiplier


def predict_seed(period, family, profile, seed, rounds=None, quantile=.5, save_to=None):
    weight_kind, linear, ensemble, variant, _ = FAMILIES[family]
    train, x, validation, mean, scale = period.matrices(profile.window)
    weights = period.weights(profile.window, weight_kind)
    y, vy, offset, eval_scale, multiplier = feature_adjustments(period, train, x, validation, variant, profile, quantile)
    params = PARAMS | {'max_depth': profile.depth, 'num_leaves': profile.leaves, 'min_data_in_leaf': profile.child,
                       'learning_rate': profile.rate, 'lambda_l2': profile.l2, 'feature_fraction': profile.column,
                       'linear_tree': str(linear).lower(), 'seed': seed}
    if variant in ('ridge', 'shallow'):
        params |= {'bagging_fraction': 1., 'bagging_freq': 0}
    if linear:
        params['linear_lambda'] = profile.linear_penalty
    if variant == 'dart':
        params['boosting_type'] = 'dart'
    if variant == 'quantile':
        params |= {'objective': 'quantile', 'alpha': quantile}
    all_predictions, selected_rounds, members = [], [], []
    try:
        for member in range(3 if ensemble else 1):
            cols = np.arange(x.shape[1])
            adjusted_weights = weights
            if member:
                previous, previous_cols = members[-1]
                train_average = np.mean([m.predict(x[:, k]) for m, k in members], axis=0)
                adjusted_weights = normalize_weights(np.clip(weights*trajectory_weights(previous, x[:, previous_cols], y, train_average), .2, 5.))
                cols = select_features(x, y, members, seed+member, 14-2*member)
            fixed_rounds = rounds[member] if rounds is not None else (int(profile.extra) if variant == 'dart' else None)
            watch = None if fixed_rounds is not None else (validation[:, cols], vy, eval_scale**2 if variant == 'volatility' else None)
            model = Booster(x[:, cols], y, adjusted_weights, params | {'seed': seed+member*1009},
                            fixed_rounds or MAX_ROUNDS, validation=watch, patience=PATIENCE)
            members.append((model, cols))
            selected_rounds.append(model.rounds)
            all_predictions.append(model.predict(validation[:, cols]))
            if save_to is not None:
                save_to.mkdir(parents=True, exist_ok=True)
                model.save(save_to/f'member_{member+1}.txt')
        if save_to is not None:
            recipe = {'features': period.columns, 'mean': mean.tolist(), 'std': scale.tolist(),
                      'columns_per_member': [cols.tolist() for _,cols in members], 'variant': variant,
                      'rounds': selected_rounds, 'training_rows': len(train), 'last_label': str(train.label_end.max().date()),
                      'volatility_days': (int(profile.extra) if profile.extra>1 else 20) if variant=='volatility' else None}
            if variant == 'ridge':
                intercept, slopes = ridge_coefficients(x, train.target.to_numpy(), penalty=len(y)*5000/3224)
                recipe |= {'ridge_intercept': float(intercept), 'ridge_slopes': slopes.tolist(), 'residual_multiplier': multiplier}
            (save_to/'inference.json').write_text(json.dumps(recipe, indent=2), encoding='utf-8')
        return offset + multiplier*np.mean(all_predictions, axis=0)*eval_scale, tuple(selected_rounds)
    finally:
        for model, _ in members:
            model.close()


def score(period, predictions):
    residual = predictions-period.validation.target.to_numpy()
    return period.strategy.score(predictions) | {'rmse': float(np.sqrt(np.mean(residual**2))), 'mae': float(np.abs(residual).mean())}


def rank_key(result):
    return (result['passes'], result['annualized_return'], result['sharpe'], -result['max_drawdown'])


def pick_candidates(primary):
    @lru_cache(maxsize=None)
    def cached(family, profile, seed):
        return predict_seed(primary, family, profile, seed)

    predictions, scores, records, winners = {}, {}, [], {}

    def remember(candidate, stage):
        subs = [cached(candidate.family, profile, seed)[0] for profile, count in candidate.plan for seed in SEEDS[:count]]
        combined = np.mean(subs, axis=0)
        result = score(primary, combined)
        predictions[candidate] = combined
        scores[candidate] = result
        rounds = [cached(candidate.family, profile, seed)[1] for profile, count in candidate.plan for seed in SEEDS[:count]]
        records.append({'family': candidate.family, 'candidate': candidate.name, 'stage': stage,
                        'total_seed_runs': len(subs), 'iterations': json.dumps(rounds), **result})
        return candidate

    incumbent = single('plain', Profile('child40'), 3)
    documented_final = single('plain', Profile('child50', child=50), 5)
    for family in FAMILIES:
        print(f'Primary validation: {family}', flush=True)
        screened = [remember(single(family, profile, 1), 'seed42') for profile in profiles(family)]
        top = sorted(screened, key=lambda trial: rank_key(scores[trial]), reverse=True)[:3]
        configs = [entry.plan[0][0] for entry in top]
        ensemble = [remember(single(family, profile, count), 'multi_seed') for profile in configs for count in (3, 5)]
        ensemble += [remember(Candidate(family, tuple((profile, 3) for profile in configs[:k])), 'top_configs') for k in (2, 3)]
        ensemble += [remember(Candidate(family, tuple((profile, 5) for profile in configs[:3])), 'top_configs')]
        if family == 'plain':
            for anchor in (incumbent, documented_final):
                if anchor not in scores:
                    remember(anchor, 'documented_control')
                if anchor not in ensemble:
                    ensemble.append(anchor)
        winners[family] = max(ensemble, key=lambda trial: rank_key(scores[trial]))
    return winners, incumbent, documented_final, scores, predictions, pd.DataFrame(records)


def fit_without_future(period, candidate, snapshot=None, seeds=SEEDS):
    predictions, steps = [], []
    for profile, count in candidate.plan:
        # The early-stop set is entirely before the evaluation period, and within the candidate's history budget.
        eligible = period.train.tail(profile.window) if profile.window else period.train
        inner_validation = eligible.tail(126)
        inner_train = eligible.loc[eligible.label_end < inner_validation.index[0]]
        internal = Period(period.prices, period.features, period.columns, inner_train, inner_validation)
        for seed in seeds[:count]:
            _, rounds = predict_seed(internal, candidate.family, profile, seed)
            folder = snapshot/profile.name/f'seed_{seed}' if snapshot is not None else None
            pred, actual = predict_seed(period, candidate.family, profile, seed, rounds=rounds, save_to=folder)
            predictions.append(pred)
            steps.append(actual)
    return np.mean(predictions, axis=0), steps


def make_period(prices, features, columns, labels, allowed, start, end, first_part):
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    train = labels.loc[(labels.index < start) & (labels.label_end < start) & labels.index.isin(allowed)]
    evaluation = labels.loc[(labels.index >= start) & (labels.index <= end) & (labels.label_end <= end)]
    if first_part == 'primary':
        evaluation = evaluation[evaluation.index.isin(allowed)]
    assert len(train) > 2500 and len(evaluation) > 200
    return Period(prices, features, columns, train, evaluation)


def save_daily(collection, period, name, predictions):
    collection.append(period.validation.assign(candidate=name, prediction=predictions).reset_index())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=DEFAULT_DATA)
    parser.add_argument('--prices', type=Path, default=DEFAULT_PRICES)
    parser.add_argument('--out', type=Path, default=Path(__file__).resolve().parent/'按B方法重新调参')
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    prices, features, columns, labels, allowed = market_data(args.data, args.prices)
    primary = make_period(prices, features, columns, labels, allowed, PRIMARY_START, DEVELOPMENT_END, 'primary')
    bearish = make_period(prices, features, columns, labels, allowed, '2022-01-01', '2022-12-31', 'bearish')
    print('Training and scoring rows:', len(primary.train), len(primary.validation), len(bearish.train), len(bearish.validation), flush=True)
    winners, incumbent, documented_final, first_scores, first_predictions, all_trials = pick_candidates(primary)
    all_trials.to_csv(out/'validation_search.csv', index=False, encoding='utf-8-sig')
    nominees = list(dict.fromkeys([incumbent, documented_final, *winners.values()]))
    checked, secondary_steps, secondary_daily = {}, {}, []
    for candidate in nominees:
        print(f'2022 check: {candidate.family}/{candidate.name}', flush=True)
        prediction, steps = fit_without_future(bearish, candidate)
        checked[candidate], secondary_steps[candidate] = score(bearish, prediction), steps
        save_daily(secondary_daily, bearish, f'{candidate.family}/{candidate.name}', prediction)

    def passes_second(candidate):
        return bool(first_scores[candidate]['passes']
                and checked[candidate]['annualized_return'] > checked[incumbent]['annualized_return']
                and first_scores[candidate]['annualized_return'] >= first_scores[incumbent]['annualized_return']-.02)

    eligible = [candidate for candidate in nominees if passes_second(candidate)]
    chosen = max(eligible, key=lambda item: rank_key(first_scores[item])) if eligible else incumbent
    frozen = {'strategy': 'local Boyd single-asset proxy', 'strategy_assumptions': SETTINGS,
              'primary': {'train_rows': len(primary.train), 'validation_rows': len(primary.validation), 'latest_label': str(primary.train.label_end.max().date())},
              'bearish': {'train_rows': len(bearish.train), 'validation_rows': len(bearish.validation), 'latest_label': str(bearish.train.label_end.max().date())},
              'notes': 'Primary uses validation RMSE early stopping then net annualized return ranking; 2022 uses an earlier inner early-stop set. Test execution follows this freeze.',
              'nominees': [{'family': item.family, 'name': item.name, 'profiles': [[asdict(p), n] for p,n in item.plan],
                            'family_winner': winners[item.family] == item, 'eligible_vs_child40x3': passes_second(item)} for item in nominees],
              'chosen': [chosen.family, chosen.name], 'incumbent': [incumbent.family, incumbent.name]}
    (out/'frozen_selection.json').write_text(json.dumps(frozen, indent=2), encoding='utf-8')

    diagnostic = make_period(prices, features, columns, labels, allowed, DEVELOPMENT_END, TEST_END, 'test')
    records, development_daily, test_daily = [], [], []
    for candidate in nominees:
        print(f'Frozen retrospective evaluation: {candidate.family}/{candidate.name}', flush=True)
        snapshot = out/'model_snapshot'/candidate.family if candidate == chosen else None
        prediction, test_steps = fit_without_future(diagnostic, candidate, snapshot)
        result = {'family': candidate.family, 'candidate': candidate.name, 'family_winner': candidate == winners[candidate.family],
                  'selected': candidate == chosen, 'passes_two_window_rule': passes_second(candidate),
                  'bearish_rounds': json.dumps(secondary_steps[candidate]), 'test_rounds': json.dumps(test_steps)}
        for section, values in (('primary', first_scores[candidate]), ('bearish', checked[candidate]), ('test', score(diagnostic, prediction))):
            result.update({f'{section}_{key}': value for key, value in values.items()})
        records.append(result)
        name = f'{candidate.family}/{candidate.name}'
        save_daily(development_daily, primary, name, first_predictions[candidate])
        save_daily(test_daily, diagnostic, name, prediction)
    for name, frame in (('finalists', pd.DataFrame(records)), ('primary_predictions', pd.concat(development_daily)),
                        ('2022_predictions', pd.concat(secondary_daily)), ('test_predictions', pd.concat(test_daily))):
        frame.to_csv(out/f'{name}.csv', index=False, encoding='utf-8-sig')
    benchmark = {name: period.strategy.score(np.zeros(len(period.validation)), buy_hold=True) for name, period in
                 [('primary', primary), ('2022', bearish), ('test', diagnostic)]}
    (out/'buy_hold.json').write_text(json.dumps(benchmark, indent=2), encoding='utf-8')
    print(f'Results written to {out}', flush=True)


if __name__ == '__main__':
    main()
