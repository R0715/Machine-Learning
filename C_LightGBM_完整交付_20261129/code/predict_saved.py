"""Load one exported trade predictor and write per-signal estimates as a CSV."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from lightgbm_native import Booster
from train_experiment import read


def predict_ensemble(directory, features, prices):
    predictions = []
    for recipe in sorted(directory.rglob('inference.json')):
        data = json.loads(recipe.read_text(encoding='utf-8'))
        inputs = features.loc[:, data['features']]
        x = ((inputs - data['mean']) / data['std']).to_numpy(dtype=np.float64)
        if not np.isfinite(x).all():
            raise ValueError('Model features must contain finite numeric values on every requested date')
        parts = []
        for number, columns in enumerate(data['columns_per_member'], start=1):
            with Booster.load(recipe.parent/f'member_{number}.txt') as model:
                if model.rounds != data['rounds'][number-1]:
                    raise ValueError(f'Unexpected number of fitted trees in {recipe.parent}')
                parts.append(model.predict(x[:, columns]))
        prediction = np.mean(parts, axis=0)
        if data['variant'] == 'ridge':
            ridge = data['ridge_intercept'] + x @ data['ridge_slopes']
            prediction = ridge + data['residual_multiplier'] * prediction
        if data['variant'] == 'volatility':
            scale = prices.open.pct_change().rolling(data['volatility_days']).std(ddof=0).clip(lower=.003)
            prediction *= scale.reindex(features.index).to_numpy()
        predictions.append(prediction)

    if not predictions:
        raise FileNotFoundError(f'No saved ensemble found in {directory}')
    estimates = np.mean(predictions, axis=0)
    if not np.isfinite(estimates).all():
        raise ValueError('Missing price history for the selected model and signal dates')
    return estimates


def verify_models(models, features, prices, reference):
    index = json.loads((models/'index.json').read_text(encoding='utf-8'))
    features = features.loc[index['first_signal']:index['last_signal']]
    reference = reference.set_index(['candidate', 'date'])
    if not reference.index.is_unique:
        raise ValueError('Reference predictions contain repeated candidate and signal dates')
    if set(reference.index.unique(level='candidate')) != {item['candidate'] for item in index['models'].values()}:
        raise ValueError('The exported models and reference candidates differ')
    for model_id, item in index['models'].items():
        target = reference.loc[item['candidate'], 'prediction']
        if not features.index.equals(target.index):
            raise ValueError(f'The expected signal dates differ for {model_id}')
        prediction = predict_ensemble(models/model_id, features, prices)
        np.testing.assert_allclose(prediction, target.to_numpy(), atol=1e-12, rtol=0, err_msg=model_id)
    return len(index['models']), len(features)


def main():
    package = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models', type=Path, default=package/'models')
    parser.add_argument('--model', help='Model ID from models/index.json. Defaults to the selected model.')
    parser.add_argument('--features', type=Path, default=package/'data/stage2/history/features_history.csv')
    parser.add_argument('--prices', type=Path, default=package/'data/clean_prices.csv')
    parser.add_argument('--start')
    parser.add_argument('--end')
    parser.add_argument('--out', type=Path)
    parser.add_argument('--verify', type=Path, help='Check all models against a reference test_predictions.csv.')
    args = parser.parse_args()

    features = read(args.features).sort_index()
    prices = read(args.prices, usecols=['date', 'open']).sort_index()
    if args.verify:
        reference = pd.read_csv(args.verify, parse_dates=['date'])
        count, rows = verify_models(args.models, features, prices, reference)
        print(f'All {count} exported models reproduced every one of their {rows} reference predictions.')
        return
    if args.out is None:
        parser.error('Provide --out for a prediction or --verify to check the full export')

    index = json.loads((args.models/'index.json').read_text(encoding='utf-8'))
    model_id = args.model or index['chosen']
    if model_id not in index['models']:
        parser.error(f"Unknown model {model_id}. Available: {', '.join(index['models'])}")
    features = features.loc[args.start or index['first_signal']:args.end or index['last_signal']]
    if features.empty or not features.index.is_unique:
        parser.error('The requested feature slice must contain unique signal dates')
    estimates = predict_ensemble(args.models/model_id, features, prices)
    result = pd.DataFrame({'date': features.index, 'prediction': estimates})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.out, index=False, encoding='utf-8-sig')


if __name__ == '__main__':
    main()
