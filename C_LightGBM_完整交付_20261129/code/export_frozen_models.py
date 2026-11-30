"""Export fitted trade predictors for every configuration in frozen_selection.json."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from train_return_tuned import (
    Candidate, DEFAULT_DATA, DEFAULT_PRICES, DEVELOPMENT_END, Profile, TEST_END,
    fit_without_future, make_period, market_data,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=DEFAULT_DATA)
    parser.add_argument('--prices', type=Path, default=DEFAULT_PRICES)
    parser.add_argument('--results', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    frozen = json.loads((args.results/'frozen_selection.json').read_text(encoding='utf-8'))
    predictions = pd.read_csv(args.results/'test_predictions.csv', parse_dates=['date'])
    predictions = predictions.set_index(['candidate', 'date'])
    if not predictions.index.is_unique:
        raise ValueError('Reference predictions contain repeated candidate and signal dates')
    data = market_data(args.data, args.prices)
    test = make_period(*data, DEVELOPMENT_END, TEST_END, 'test')
    index = {'target': 'open[T+2] / open[T+1] - 1', 'models': {}}

    for nominee in frozen['nominees']:
        family, name = nominee['family'], nominee['name']
        model_id = f'plain_{name}' if family == 'plain' else family
        label = f'{family}/{name}'
        plan = tuple((Profile(**profile), count) for profile, count in nominee['profiles'])
        candidate = Candidate(family, plan)
        print(f'Exporting {label}', flush=True)
        inferred, _ = fit_without_future(test, candidate, args.out/model_id)
        expected = predictions.loc[label, 'prediction']
        if not expected.index.equals(test.validation.index):
            raise ValueError(f'Signal dates differ for {label}')
        np.testing.assert_allclose(inferred, expected.to_numpy(), atol=1e-12, rtol=0, err_msg=label)
        index['models'][model_id] = {'candidate': label, 'family': family, 'profiles': nominee['profiles']}
        if [family, name] == frozen['chosen']:
            index['chosen'] = model_id

    index.update({'first_signal': test.validation.index.min().date().isoformat(),
                  'last_signal': test.validation.index.max().date().isoformat()})
    (args.out/'index.json').write_text(json.dumps(index, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
