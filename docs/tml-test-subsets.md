# SegmentDB TML · PPG-BP and Ring-BP-Dynamic

[Chinese guide](tml-test-subsets.zh-CN.md) · [Paper and Table 10](https://doi.org/10.34133/hds.0511) · [Code license](../LICENSE)

The repository includes the **PPG-BP split, selection rules and processing code**. Download the source separately. No generated tables, archived predictions, model weights or Ring-BP-Dynamic split are included. All steps below run on a CPU with Python 3.11.

## Rebuild PPG-BP from Figshare

1. Visit [PPG-BP Database v5](https://doi.org/10.6084/m9.figshare.5459299.v5). Download [PPG-BP Database.zip](https://ndownloader.figshare.com/files/9441097) as an individual file. Leave it compressed. The script validates the original file's SHA-256 and rejects repacked copies and the combined Figshare download.
2. Run the following from the repository root. Replace the path with the location of your ZIP. After installing the dependencies you can run the builder offline.

```bash
python -m pip install -e ".[ppgbp]"
python -m examples.replay_ppgbp "/path/to/PPG-BP Database.zip"
```

The default test output is `cohorts/ppg-bp-test/`. Use a fresh `--root` directory for a second run. To include **both** external partitions in a separate directory, use the following command.

```bash
python -m examples.replay_ppgbp "/path/to/PPG-BP Database.zip" --scope paper
```

| Directory | Groups | Historical file | Later batch only | Windows missing all 30 inputs |
| --- | ---: | --- | --- | ---: |
| `cohorts/ppg-bp-test/` | 73 | `historical-test.parquet` (154 rows) | `deduplicated-test.parquet` (77 rows) | 46 |
| `cohorts/ppg-bp-paper/` | 219 | `historical-external.parquet` (452 rows) | `deduplicated-external.parquet` (226 rows) | 133 |

The [builder](../examples/replay_ppgbp.py) checks a canonical digest of all historical keys, split assignments, labels and features at the archived four-decimal precision. It checks that the deduplicated table matches the later batch exactly and reads both files back before completing the build. Each directory contains a local `replay.json` report. Validation used Python 3.11, NumPy 1.26.4, SciPy 1.14.1, pandas 2.2.3, PyArrow 17.0.0 and openpyxl 3.1.5.

### How the original split and features are recovered

- The [split file](../splits/ppg-bp-v5.json) uses one-based positions after sorting the 219 source records by numeric `subject_ID`. The 73 entries in `test_positions` come from the saved test assignments. The other 146 groups form the saved train partition. The original split was unseeded. All PPG-BP groups were external to the model trained on VitalDB.
- `last_clip` lists the last retained recording (1–3) for each position. The [signal code](../segmentdb/ppgbp.py) resamples 2,100 samples to 210, smooths the signal, detects valleys and subtracts a cubic spline baseline. When an earlier clip has too few knots for the spline, the historical processing keeps an empty row and continues. This contributes four extra windows in the test split and seven across the full cohort.
- `second_choice_positions` selects the second eligible beat for the indicated positions. The original routine could draw a random beat. For 37 rejected final clips with two candidates, the original draw was unavailable. Using the first candidate reproduces every recorded rejection. The code reproduces the archived outputs without claiming to recover the original random sequence.
- Both batches share a representative pulse when available. The earlier Hx and SEN calculations count distinct amplitudes at full precision. The later batch rounds amplitudes to two decimals first. Missing beats remain missing. Both versions were checked against the saved feature tables by group and window, including all 30 inputs, batch, split and reference pressures.

### Evaluate locally generated tables

Generated group keys are based on public positions and window IDs use the zero-based source clip index. These keys differ from the random codes in previously exported private archives. Always generate predictions with the same local table. The local builder has no prediction archive or original weights. It cannot reproduce the published scores by itself.

For example, if you have an authorized VitalDB feature table with its original assignments, run the following commands on the local deduplicated test file. Use a fresh output directory.

```bash
python -m pip install -e ".[models,ppgbp]"
python -m examples.train_vitaldb cohorts/vitaldb.parquet runs/ppg-local --tml --split original --model linear_regression --external cohorts/ppg-bp-test/deduplicated-test.parquet
python -m examples.evaluate_tml cohorts/ppg-bp-test/deduplicated-test.parquet runs/ppg-local/ppg-bp.parquet --scope subset
```

To evaluate both historical batches, use `historical-test.parquet` in both commands with a new output directory. For a full-cohort historical evaluation use `cohorts/ppg-bp-paper/historical-external.parquet` in both commands and set the evaluator to `--scope paper`. Single-batch comparisons always use `--scope subset`.

The public ordering makes the selection linkable to the source data. Keep the source ZIP, generated features and predictions out of version control. Cite [Liang et al.](https://doi.org/10.1038/sdata.2018.20), [PPG-BP v5](https://doi.org/10.6084/m9.figshare.5459299.v5) and [SegmentDB](https://doi.org/10.34133/hds.0511).

## Source code

Start with [the training command](../examples/train_vitaldb.py) and follow `fit_predict` in [the shared model implementation](../segmentdb/modeling.py). The functions `_regressor` and `_search_stages` define the estimators and their search spaces. The [subset checker](../examples/check_tml_subsets.py) verifies the two versions before [the evaluator](../examples/evaluate_tml.py) aligns and scores predictions. The [training tests](../tests/test_modeling.py) use synthetic inputs.

## Choose one version

| Test subset | Record groups | Historical rows | Deduplicated rows | Windows missing all 30 inputs |
| --- | ---: | ---: | ---: | ---: |
| PPG-BP | 73 | 154 | 77 | 46 |
| Ring-BP-Dynamic | 10 | 348 | 174 | 0 |

- **Historical** · `historical-test.parquet` keeps both archived feature batches, `earlier` and `later`, for every window. Use it to score the saved predictions without training. Both rows share a reference pressure pair.
- **Deduplicated** · `deduplicated-test.parquet` keeps the `later` batch, which matches the preserved single-batch warehouse snapshot. Use it to evaluate one prediction per window and target. It is an exact subset of the historical file.

Choose one file per dataset per run. Concatenating them would count the later batch twice. In PPG-BP the two batches differ in Hx and SEN for the 31 test windows with a representative beat. The other 46 windows are retained with all predictors missing. In Ring the same windows have different selected beats across batches.

The published external evaluation used both saved partitions, including 452 PPG-BP and 792 Ring-BP-Dynamic rows. Only VitalDB supplied training data. The test-only commands below use `--scope subset`. Cite the published paper for Table 10 results.

## Install and check

From the directory containing `pyproject.toml`, use a clean Python 3.11 environment. The following synthetic checks work with the source archive alone.

```bash
python -m pip install -e ".[models,ppgbp]"
python -m unittest discover -s tests -p "test_replay_ppgbp.py"
python -m unittest discover -s tests -p "test_modeling.py"
python -m unittest discover -s tests -p "test_evaluate_tml.py"
python -m unittest discover -s tests -p "test_check_tml_subsets.py"
```

## Check a separate archive with saved predictions

Skip this step for locally rebuilt tables. The following checker requires an authorized archive containing matching observations, predictions and scores. Extract each package under `cohorts/` in a separate checkout or use a separate root.

```text
cohorts/
  ppg-bp-test/
  ring-bp-dynamic-test/
```

Each directory contains both feature tables, `archive-predictions.parquet`, `test-scores.csv`, a README, a manifest and SHA-256 checksums. Run the following offline check. It verifies file hashes, test-only assignments, batch selection, labels and archived prediction coverage. It does not fit models or calculate performance.

```bash
python -m examples.check_tml_subsets --root cohorts
```

With just one package, add `--dataset ppg-bp` or `--dataset ring-bp-dynamic`. Expect 77 and 174 distinct windows, respectively.

## Score the historical version

The saved predictions make this path runnable with just the code and a test package. Run the command for the dataset you have. Each command writes a new CSV. Choose a fresh filename on a second run.

```bash
python -m examples.evaluate_tml cohorts/ppg-bp-test/historical-test.parquet cohorts/ppg-bp-test/archive-predictions.parquet --scope subset --output ppg-historical.csv
python -m examples.evaluate_tml cohorts/ring-bp-dynamic-test/historical-test.parquet cohorts/ring-bp-dynamic-test/archive-predictions.parquet --scope subset --output ring-historical.csv
```

Compare the resulting CSV with `test-scores.csv` in the matching directory. Scores are computed for each record group and then averaged with equal weight. ME, MAE, population SDE and RMSE are in mmHg. R is Pearson correlation. `n_subjects` excludes undefined values for that metric. A constant reference pressure within a group makes R undefined.

Each model has two archived predictions per target and window. `prediction_slot` 0 and 1 preserve the pair, but the original predictions did not identify their feature batch. **Never select slot 1 as a shortcut for the later batch.** The evaluator rejects archived predictions paired with a single batch.

## Score the deduplicated version

Use fresh predictions with an explicit `batch` column. The two paths below produce or consume the same file format.

### Option A · Train on separate VitalDB features

Provide your own authorized `cohorts/vitaldb.parquet`. It needs `dataset` set to `vitaldb`, `subject_id`, `window_id`, `original_split` (`train` or `test`), `sbp`, `dbp` and the [30 raw predictors](../segmentdb/modeling.py). The training command checks group separation and fits preprocessing on the training partition. External test labels never enter training. Use a new output directory. Remove an unused `--external` argument if you only have one dataset.

```bash
python -m examples.train_vitaldb cohorts/vitaldb.parquet runs/linear --tml --split original --model linear_regression --external cohorts/ppg-bp-test/deduplicated-test.parquet --external cohorts/ring-bp-dynamic-test/deduplicated-test.parquet
```

The default example fits independent ordinary least squares estimators for SBP and DBP. It writes predictions only. The supported model names are `linear_regression`, `lasso_regression`, `bayesian_regression`, `decision_tree`, `random_forest`, `gbdt`, `adaboost`, `knn`, `xgboost`, `lightgbm` and `catboost`. Install `python -m pip install -e ".[models,boosters]"` for the last three. Use `--model all` for all families. `--tune` enables the available model-specific searches.

### Option B · Supply predictions from your own model

Use one Parquet file per dataset. Each combination of `dataset`, `subject_id`, `window_id`, `batch`, `model` and `target` must have exactly one finite numeric `prediction` in mmHg. Copy the observation keys from the deduplicated file, use `later` for `batch`, one of the supported model names, and both `SBP` and `DBP` for each model. Replace the prediction paths below with your own if needed.

### Evaluate either option

```bash
python -m examples.evaluate_tml cohorts/ppg-bp-test/deduplicated-test.parquet runs/linear/ppg-bp.parquet --scope subset --output ppg-deduplicated.csv
python -m examples.evaluate_tml cohorts/ring-bp-dynamic-test/deduplicated-test.parquet runs/linear/ring-bp-dynamic.parquet --scope subset --output ring-deduplicated.csv
```

## Interpretation and data use

- A window is identified by `dataset`, `subject_id` and `window_id`. The two versions share relabeled group and window codes within a build. `subject_seg_id` repeats the group code. All rows have `original_split=test`. SBP and DBP are in mmHg. The 31st predictor is derived as `ST = PW - DT`. Nonfinite values and −99999 are missing.
- Archived outputs labeled Linear Regression and Lasso coincide. The portable code fits distinct estimators. In the full research archive, some PPG-BP Lasso and both datasets’ CatBoost DBP values differed from Table 10. Historical replay preserves the recorded outputs and leaves publication values untouched.
- The MIT license covers the code. Test records and predictions are distributed separately and can still be linkable. Confirm source permissions before sharing. Cite [SegmentDB](https://doi.org/10.34133/hds.0511) and, for PPG-BP, [Liang et al.](https://doi.org/10.1038/sdata.2018.20) and the [dataset](https://doi.org/10.6084/m9.figshare.5459299).
