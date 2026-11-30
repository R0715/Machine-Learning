"""Rerun the coursework experiment using only input files inside this package."""

import argparse
import subprocess
import sys
from pathlib import Path


def main():
    package = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=package/'reproduced')
    args = parser.parse_args()
    out = args.out.resolve()
    if out in (package, package/'data', package/'models', package/'results'):
        parser.error('Choose an output directory outside the original data, models and results')
    results, models = out/'results', out/'models'
    data = package/'data/stage2'
    prices = package/'data/clean_prices.csv'

    def run(script, *options):
        subprocess.run([sys.executable, '-B', str(package/'code'/script), *map(str, options)],
                       cwd=package, check=True)

    for script in ('train_return_tuned.py', 'train_return_supplement.py', 'calibrate_quantile_interval.py'):
        run(script, '--data', data, '--prices', prices, '--out', results)
    run('export_frozen_models.py', '--data', data, '--prices', prices, '--results', results, '--out', models)
    run('predict_saved.py', '--models', models, '--verify', results/'test_predictions.csv')
    print(f'Reproduced results and models are in {out}')


if __name__ == '__main__':
    main()
