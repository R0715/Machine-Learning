# ChiNext 399006 D-Group Leak-Free Ablation Suite

Modular, leak-free experimental suite for ChiNext Index (`399006`) daily index enhancement (Member D: validation, ablation, evaluation, and reproducible packaging), strictly restricted to `date <= 2025-10-10`.

## 1. Environment Setup (`uv` + Python 3.12) & Verified Package Matrix

Create the isolated virtual environment and install dependencies:

```zsh
export PATH="$HOME/.local/bin:/opt/homebrew/bin:$PATH"
uv venv /tmp/chinext_ml_venv --python 3.12
uv pip install --python /tmp/chinext_ml_venv/bin/python -r d_group/d_group_experiments/requirements_d.txt
```

If `import lightgbm` fails due to missing OpenMP runtime on macOS:

```zsh
brew install libomp
```

Verify imports and device availability:

```zsh
/tmp/chinext_ml_venv/bin/python -c "import numpy, pandas, sklearn, lightgbm, scipy, torch, joblib, pytest, matplotlib; print('OK', 'MPS=', torch.backends.mps.is_available())"
```

### Verified Runtime & Package Versions (`results/run_manifest.json`, `2026-11-27T14:32:02Z`)

| Component | Verified Version | Constraint (`requirements_d.txt`) |
|---|---|---|
| Python | `3.12.13` | Python 3.11 / 3.12 |
| `numpy` | `2.5.5` | `>=2.2,<3` |
| `pandas` | `2.3.3` | `>=2.2,<3` |
| `scikit-learn` | `1.6.1` | `==1.6.1` |
| `lightgbm` | `4.6.0` | `==4.6.0` |
| `torch` | `2.15.0` (MPS enabled) | `>=2.5,<3` |
| `scipy` | `1.18.1` | `>=1.14,<2` |
| `joblib` | `1.6.0` | `>=1.4,<2` |
| `pytest` | `8.4.2` | `>=8,<9` |
| `matplotlib` | `3.11.2` | `>=3.9,<4` |

> **`PYTHONPATH` Requirement**: Run commands from the repository root (`Machine-Learning/`) with `PYTHONPATH=.:d_group` so both the upstream repo (`src/`, `vendor/`, `config/`) and `d_group_experiments` resolve automatically.

## 2. Package Layout

- `anti_leakage.py`: Hard cutoff `<= 2025-10-10`, SHA-256 verification of frozen upstream assets (`strategy_frozen.json`, `manifest.json`, `preprocessing.json`, `clean_prices.csv`), and purge/embargo assertion helpers.
- `data_pipeline.py`: Loads `clean_prices.csv` (`<= 2025-10-10`), computes `src.features.build_features` + `trade_ret` / `close_ret` + causal volatilities (`ret_vol_20`, EWMA `span=20`), constructs `folds.csv` (2022–2025), `val_2024_2025` slice, pre-2022 3-subfold inner OOF (`2019–2021`, 724 rows), purged+embargoed inner validation splits (`val_len=252`, `>= 2d` purge + `5d` embargo, `idx_gap >= 8`), and causal `seq64` windows.
- `models_core.py`: Genuine wrappers for `Ridge`, `LightGBM`, `TQNet`, and `PatchTST` supporting F2 baselines, F3 volatility standardization / WLS / causal `InputOnlyRevIN`, F6 losses (`Huber`, `SmoothL1`, `Hybrid SmoothL1+IC`, `SoftSharpe`, Multi-Task `[trade_ret, close_ret]`), and F9 multi-seed/subspace bagging, train-only `[2%, 98%]` label winsorization, and `PatchTST(decomposition=True, kernel_size=25)`.
- `ensembles_calibration.py`: F4 periodic/rolling retraining (with warm-start and fresh DL refits), F5 exponential time decay + Mahalanobis regime-similarity weighting (`LedoitWolf`), F7 causal OOF ensembling (`Equal`, `Inv-MSE`, `NNLS`, `Simplex-Ridge`, `RankAvg`, `Online Discounted Hedge`, `Exp3.S` w/ strict 2-day realization lag `s <= t - 2`), and F9 7A/7D causal calibration, disagreement shrinkage, and OOF meta-labeling.
- `backtest_eval.py`: Wraps `src/weighted_backtest.py` (`initial_cash=100000`, next-day open, T+1, exact group fees) under `sign` & frozen `CostAwareStrategy`, computes DSR (`N=82, T=906`), CSCV PBO (`S=12`, 924 splits), Member D retention gate (`>=3/4` folds & worst-fold MDD delta `<= +2pp`), and single-rule frozen strategy ablations.
- `run_all_experiments.py`: Deterministic CLI runner generating all CSV/JSON artifacts under `results/` and `experiment_d.py`-compatible prediction CSVs under `results/preds/`.
- `tests/test_compliance.py`: Automated `pytest` suite containing 10 tests:
  1. `test_date_cutoff_and_frozen_sha256` (cutoff `<= 2025-10-10`, 3,729 rows, frozen SHA-256 verification)
  2. `test_exact_match_folds_csv` (exact row/date parity with `创业板指_D组回测与消融.zip/folds.csv`)
  3. `test_exact_match_preprocessing_json` (exact `[1%, 99%]` clip bounds & z-score parity with `dataset/revised/preprocessing.json`)
  4. `test_exact_match_validation_summary_benchmarks` (`Buy&Hold` / `DualMA` exact parity with `validation/summary.csv`)
  5. `test_inner_purge_embargo_and_seq64_causality` (`idx_gap >= 8` purge+embargo & future-perturbation invariance of `seq64`)
  6. `test_input_only_revin_batch_and_future_invariance` (`InputOnlyRevIN` batch/sample independence)
  7. `test_online_hedge_and_exp3s_two_day_lag_causality` (strict `s <= t - 2` realization lag invariance)
  8. `test_t1_and_fee_rules_and_empty_trades_guard` (T+1 enforcement, min 5 RMB / 0.0003 / 1e-5 / 5e-4 fee math, and zero-trade empty-fills safety)
  9. `test_simplex_ridge_non_uniform_convergence` (`_solve_simplex_ridge` non-uniform simplex convergence under `O(1e-4)` variance scale)
  10. `test_end_to_end_determinism_fast_smoke` (two independent `--fast-smoke` end-to-end runs matching within `1e-10`)

## 3. Running Tests & Full Experiments

### 3.1 Automated Tests (`pytest`)

**Fast compliance verification** (9 tests, ~1.5 seconds; recommended for daily checks):
```zsh
PYTHONPATH=.:d_group pytest -v -k "not determinism" \
  d_group/d_group_experiments/tests/test_compliance.py
```

**Full suite including end-to-end dual-run determinism** (10 tests, ~23 minutes on CPU because `test_end_to_end_determinism_fast_smoke` executes two full `--fast-smoke` pipeline runs):
```zsh
PYTHONPATH=.:d_group pytest -v \
  d_group/d_group_experiments/tests/test_compliance.py
```

### 3.2 Reproducing the Official `results/` Artifacts

**Canonical MPS command** (used to generate the committed `results/` artifacts in `753.868s` ≈ 12.6 min on Apple M5; `run_manifest.json` timestamp `2026-11-27T14:32:02Z`, `fast_smoke: false`, `n_trials_frozen: 82`):
```zsh
PYTHONPATH=.:d_group python -m d_group_experiments.run_all_experiments \
  --device mps --seed 42 --batch-size 128
```

**CPU fallback** (on machines without Apple Silicon MPS; produces equivalent results with longer DL runtime):
```zsh
PYTHONPATH=.:d_group python -m d_group_experiments.run_all_experiments \
  --device cpu --seed 42 --batch-size 128
```

CLI options:
- `--device {cpu,mps,auto}` (default: `cpu`)
- `--seed 42`
- `--batch-size 128`
- `--output-dir <path>` (default: `d_group_experiments/results`)
- `--fast-smoke` (2-epoch unit-test smoke mode only; do not overwrite official `results/` with `--fast-smoke`)

## 4. Output Artifacts & Schema Inventory (`results/`)

| Artifact Path | Shape / Count | Description |
|---|---|---|
| `results/run_manifest.json` | JSON (`11` top-level keys) | Run timestamp, CLI seed/device, runtime (`753.868s`), `max_price_date = 2025-10-10`, `n_trials_frozen = 82`, `causal_best_half_life = 756`, SHA-256 of frozen inputs, package versions |
| `results/fold_comparison.csv` | `(664, 26)` | Per-fold (`2022, 2023, 2024, 2025`) metrics for all `82` variants (`sign` & `frozen`) + `2` benchmarks (`4 * (82*2 + 2) = 664` rows): returns, Sharpe, Calmar, MDD, fees, turnover, IC, RMSE, direction accuracy |
| `results/fold_summary.csv` | `(166, 30)` | 4-fold mean & worst-fold summary for all `82` variants × `2` strategies + `2` benchmarks (`82*2 + 2 = 166` rows), plus `gate_ref`, `gate_beat_folds`, `gate_worst_mdd_delta`, `gate_pass` (`34/82` PASS) |
| `results/val_2024_2025_comparison.csv` | `(166, 25)` | Official validation-slice (`2024-10-11` to `2025-10-10`, 241 signal rows) comparison across all `82` variants (`sign` & `frozen`) + `2` benchmarks |
| `results/risk_ablation.csv` | `(168, 18)` | Single-rule frozen strategy ablations (`6` rules × `7` representative models × `4` folds = `168` rows): `frozen_ref`, `no_drawdown_stop`, `cooldown_1`, `risk_aversion_1`, `risk_aversion_10`, `cost_aversion_0.01` |
| `results/dsr_pbo_diagnostics.json` | JSON | Multiple-testing diagnostics across `N = 82` variants (`T = 906` days): `sr0_daily = 0.069996`, `sr0_annualized = 1.1111`, per-variant DSR, CSCV PBO (`S = 12`, `924` splits, `pbo = 173/924 = 18.72%`), and per-fold OOF ensemble weights |
| `results/preds/<window>/<model>.csv` | `40` CSVs (`5` windows × `8` models) | Standard `experiment_d.py compare` prediction files across `fold_2022`, `fold_2023`, `fold_2024`, `fold_2025`, and `val_2024_2025` for `f2_{ridge,lightgbm,tqnet,patchtst}` and `ens_{equal,simplex_ridge,rank_avg,online_hedge}` |

## 5. Compatibility & Verification with `experiment_d.py compare`

Exported prediction CSVs under `results/preds/fold_2022..2025/` and `results/preds/val_2024_2025/` follow the exact `experiment_d.py compare` schema (`date, return_start_date, return_end_date, y_true_ret, pred_trade_ret`).

Note two usage details of `experiment_d.py`:
1. Always pass a price file filtered to `date <= 2025-10-10`.
2. `--output` must point to a non-existent directory inside a temporary folder (`experiment_d.py` creates it and errors if it already exists).

Run the following copy-pasteable snippet to verify exact `0.000e+00` parity on `fold_2025` (`2025-01-02` to `2025-10-09`):

```zsh
TMP_D=$(mktemp -d)
python -c "import pandas as pd; df=pd.read_csv('data/clean_prices.csv'); df[df['date']<='2025-10-10'].to_csv('$TMP_D/clean_prices_cutoff.csv', index=False)"
python d_group/experiment_d.py \
  --prices "$TMP_D/clean_prices_cutoff.csv" compare \
  --start 2025-01-02 --end 2025-10-09 \
  --config config/strategy_frozen.json \
  --output "$TMP_D/replay_2025" \
  --prediction f2_ridge=d_group/d_group_experiments/results/preds/fold_2025/f2_ridge.csv \
  --prediction ens_equal=d_group/d_group_experiments/results/preds/fold_2025/ens_equal.csv \
  --prediction ens_simplex_ridge=d_group/d_group_experiments/results/preds/fold_2025/ens_simplex_ridge.csv
cat "$TMP_D/replay_2025/summary.csv"
rm -rf "$TMP_D"
```

(To verify `val_2024_2025`, substitute `--start 2024-10-11 --end 2025-10-10` and `preds/val_2024_2025/*.csv`.)

## 6. Checksums & Anti-Leakage Verification

All frozen upstream assets (commit `71b4bfa9ec5ba9a2b4b834cf62729612d748c82a`), baseline CSVs, and generated `results/` artifacts carry exact SHA-256 digests:

| Category | File | SHA-256 Digest |
|---|---|---|
| Frozen Upstream | `config/strategy_frozen.json` | `e75c757284877ab0a52a4a6e6147915a515f7fed43cd75f863fc4337dab7ca23` |
| Frozen Upstream | `dataset/revised/manifest.json` | `479bea62b162afe491cdfaa9e6bcb2ffc03759ec593db22b275ad02bd8774f5c` |
| Frozen Upstream | `dataset/revised/preprocessing.json` | `00e88089ea82ab890234b36b48043e98c370e5b603d82d93a936edb9142e8984` |
| Frozen Upstream | `data/clean_prices.csv` | `894531cd85d98f18d01b81a4beb85ddda2a10d0d854123bdb4b46151a23fafe7` |
| Generated Output | `results/run_manifest.json` | `24377ed1cdeaa0e9d2ba67b67dc121c2f51243577fe80db3bcbe15e516d23495` |
| Generated Output | `results/fold_comparison.csv` | `6b91ac5b99909e7676bb0037e44a695dd95ef15bf02707b7ef7d847a1ff64f4b` |
| Generated Output | `results/fold_summary.csv` | `35c47064b3d7416a6a791b01f379a713dbfc049e0e3b5cad9f2db3d3919e4152` |
| Generated Output | `results/val_2024_2025_comparison.csv` | `78a8aba643a4eaf190e6f11a1f31d3a892bfe9642b81cef9ddfcf5ab97ffb0c4` |
| Generated Output | `results/risk_ablation.csv` | `42e6a99f1b62e9ad4334d8c6d3c0df7d57666207360f0c0459887a5386c5ed55` |
| Generated Output | `results/dsr_pbo_diagnostics.json` | `35b31c8b9d87a47d9822fa5f35bb8cf7e6459a2e16f6b6c188b4efaafcc2591c` |

One-command SHA-256 verification (run from repository root):

```zsh
shasum -a 256 \
  config/strategy_frozen.json \
  dataset/revised/manifest.json \
  dataset/revised/preprocessing.json \
  data/clean_prices.csv \
  d_group/d_group_experiments/results/run_manifest.json \
  d_group/d_group_experiments/results/fold_comparison.csv \
  d_group/d_group_experiments/results/fold_summary.csv \
  d_group/d_group_experiments/results/val_2024_2025_comparison.csv \
  d_group/d_group_experiments/results/risk_ablation.csv \
  d_group/d_group_experiments/results/dsr_pbo_diagnostics.json
```
