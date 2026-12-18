# Generalization of pulse-based BP models

The [SegmentDB paper](https://doi.org/10.34133/hds.0511) evaluates a model trained on VitalDB against held-out VitalDB subjects and five external cohorts. Tables 8–10 describe the cohorts, error criteria and subject-level results.

For synthetic checks, historical prediction replay and single-batch evaluation, start with the [TML guide](tml-test-subsets.md). The two test subsets and model weights are excluded from this code release. Use the TML commands for two-batch files so the batch key is preserved.

## Run a comparison

Start with the `pulse-features` Parquet output for each **quality-selected** cohort. The [Spark pipeline](pyspark.md) extracts representative PPG pulses and records median SBP and DBP in mmHg. Each input row must have a dataset name, an explicit deidentified `subject_id`, a recording ID (`subject_seg_id`) and a `window_id`. Keep the same subject ID across all recordings of one person within each dataset.

From the repository root, install the CPU models and Spark support. Replace the example paths with paths to your data.

```bash
python -m pip install -e '.[models,spark]'
python examples/train_vitaldb.py pulses/vitaldb runs/linear \
  --external pulses/mimic-iii --external pulses/bcg \
  --external pulses/queensland --external pulses/ring-bp-dynamic \
  --external pulses/ppg-bp --model linear_regression --seed 0
python -m segmentdb.warehouse evaluate vitaldb runs/linear scores/vitaldb --level subject
python -m segmentdb.warehouse evaluate bcg runs/linear scores/bcg --level segment
```

Provide each cohort once. You can omit any external dataset or pass a combined Parquet table as the first argument. The CPU training script reads the selected columns into memory with pandas. Plan for the projected dataset, model and temporary arrays to fit in RAM. Use a new output directory for each run. Only held-out predictions are written to `predictions.parquet` with the four input keys, `model`, `target` (`sbp` or `dbp`), `label` and `prediction`. Keep these files with the restricted study inputs.

## Inputs and split

`segmentdb.modeling.read_pulses(path)` projects 30 raw feature columns, both BP labels and the four keys. `pulse_predictors(frame)` returns the 31 predictors used by the shared training utility. It renames `HR`, `HR_p075`, `HR_p025`, `S_p025` and `D_p05` to `PW`, `PW75`, `PW25`, `SW25` and `DW50` respectively and derives `ST = PW - DT`. Here `HR` stores a pulse width. Nulls, nonfinite values and legacy `-99999` sentinels are treated as missing. The script omits missing labels separately for each target.

Use `--split original` to read the saved VitalDB assignments from `original_split`. The archive contains 2,099 training and 1,034 test groups, disjoint and consistent with 3,133 in Table 8. Page 14 reports 1,033 test subjects. All 22 archived model-target output sets match the 1,034 test groups. External rows are held out regardless of their original partition.

The alternative `--split seeded` uses scikit-learn's `train_test_split(test_size=0.33)` on sorted VitalDB IDs with a default seed of 0. The historical utility did not specify a seed. Matching the counts with a seeded reconstruction does not recover membership. The TML CLI defaults to original assignments. The Spark-compatible output mode defaults to a seeded split.

## Estimators and tuning

Each invocation fits independent regressors for SBP and DBP. The default uses the untuned estimators. Add `--tune` for the search procedures present in the model-specific scripts. The paper describes Bayesian optimization with five folds. The scripts use several strategies.

| Model argument | Search with `--tune` |
| --- | --- |
| `linear_regression`, `lasso_regression`, `bayesian_regression` | Direct fit, including Lasso with 2,000 maximum iterations and Bayesian ridge |
| `knn` | Grid over 3–19 neighbors, minimizing mean squared error |
| `decision_tree`, `adaboost` | Grid minimizing mean absolute error |
| `xgboost` | Six successive grids minimizing mean absolute error |
| `random_forest`, `gbdt`, `lightgbm`, `catboost` | Bayesian search over discrete choices, minimizing mean absolute error |

Install `python -m pip install -e '.[models,boosters]'` to use XGBoost, LightGBM or CatBoost. Full searches can require many hours. The five folds split training **rows**, so a subject can occur in multiple folds. Final test subjects stay separate. The decision-tree grid omits invalid leaf weights above 0.5 and the obsolete `auto` alias for all features. As in the scripts, AdaBoost searches the learning rate with 1,000 estimators and refits with the library's default estimator count.

The three external boosting libraries handle missing values directly. The other models use mean imputation, with min–max scaling for kNN. By default each transformation is fitted only on its training rows, including within cross-validation. For comparison, `--subject-preprocessing` fits the test transformations separately on each held-out subject, using zero fill for kNN before rescaling. That option follows the original test scripts and requires access to the subject's entire feature distribution.

## Spark metrics

`segmentdb.evaluation.evaluate_predictions(frame, level="subject")` computes each subject's scores and averages each defined metric with equal weight, as in Table 10. Use `subject_metrics(frame)` for individual scores. In subject mode `n` counts subjects and `n_sde` and `n_r` count those with defined sample SD and Pearson correlation. A constant reference, such as a single PPG-BP cuff reading shared by several clips, gives undefined correlation.

In segment mode `n` counts valid prediction pairs. This mode also reports cumulative percentages within 5, 10 and 15 mmHg, including the boundaries, and the corresponding Table 9 BHS grade. Both modes use prediction minus reference for mean error and report MAE, RMSE and Pearson correlation. The `sde` column uses the sample standard deviation in Eq. 10. The `std` column follows the population standard deviation in the original evaluation code. These research summaries alone cannot establish clinical compliance.
