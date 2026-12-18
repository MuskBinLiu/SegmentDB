"""Score archived or new BP predictions for one external TML cohort.

Paper scope scores both batches and both historical splits. Subset scope
accepts selections such as the original test split. Archived predictions
require both batches even in subset scope. Scores are means across subjects.
SDE uses the historical population SD.
"""

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from segmentdb.modeling import MODELS, PULSE_COLUMNS


_WINDOW = ["dataset", "subject_id", "window_id"]
_OBSERVATIONS = [*_WINDOW, "batch", "original_split", "sbp", "dbp", *PULSE_COLUMNS[6:]]
_PREDICTIONS = [*_WINDOW, "model", "target", "prediction"]
_REFERENCE_KEY = ["dataset", "model", "target", "metric"]
_TARGETS = ("SBP", "DBP")
# Each historical split has (subjects, distinct windows), with two rows per window.
_PAPER = {
    "ppg-bp": {"train": (146, 149), "test": (73, 77)},
    "ring-bp-dynamic": {"train": (18, 222), "test": (10, 174)},
}


def _check_numbers(frame, columns):
    for name in columns:
        values = frame[name]
        if (values.dtype.kind not in "iuf" or values.isna().any()
                or not np.isfinite(values).all() or values.eq(-99999).any()):
            raise ValueError(f"Expected finite numeric {name} values without missing sentinels")


def _check_keys(frame, dataset, key, extra=()):
    if frame.empty or not frame["dataset"].isin([dataset]).all():
        raise ValueError("Use nonempty files for the same single dataset")
    if key == "batch":
        if not frame[key].isin(["earlier", "later"]).all():
            raise ValueError("Expected batch earlier or later")
    elif frame[key].dtype.kind not in "iu" or not frame[key].isin([0, 1]).all():
        raise ValueError("Expected integer prediction_slot 0 or 1")
    for name in ("subject_id", "window_id"):
        values = frame[name]
        if (values.isna().any() or values.astype("string").str.strip().eq("").any()
                or (values.dtype.kind == "f" and not np.isfinite(values).all())):
            raise ValueError(f"Expected a valid {name} for every row")
    if frame.duplicated([*_WINDOW, key, *extra]).any():
        raise ValueError("Duplicate row key within observations or a model/target")


def _check_cohort(frame, scope, key):
    """Validate subject splits and window labels.

    Return the dataset name and the number of distinct windows across batches.
    """
    if frame.empty or not frame["dataset"].isin(_PAPER).all():
        raise ValueError("Expected observations from ppg-bp or ring-bp-dynamic")
    dataset = frame["dataset"].iat[0]
    _check_keys(frame, dataset, "batch")
    _check_numbers(frame, ["sbp", "dbp"])
    if not frame["original_split"].isin(["train", "test"]).all():
        raise ValueError("Expected original_split train or test")
    if frame.groupby("subject_id", observed=True)["original_split"].nunique().gt(1).any():
        raise ValueError("A subject cannot appear in both original splits")
    windows = frame.groupby(["subject_id", "window_id"], observed=True)
    if windows[["sbp", "dbp"]].nunique().gt(1).any().any():
        raise ValueError("BP labels must agree across batches for each window")
    # _check_keys validates batch names and uniqueness, so two rows per
    # window guarantee one observation from each batch.
    if scope == "paper" or key == "prediction_slot":
        if not windows.size().eq(2).all():
            raise ValueError("Paper scope and archived predictions require both batches of every window")
    if scope == "paper":
        # Table 10 evaluates both external splits. Training used VitalDB alone.
        for split, (subjects, count) in _PAPER[dataset].items():
            part = frame[frame["original_split"].eq(split)]
            if part["subject_id"].nunique() != subjects or len(part) != 2 * count:
                raise ValueError(f"Paper scope requires {subjects} subjects and {count} "
                                 f"distinct windows in the original {split} split")
    return dataset, windows.ngroups


def _scores(actual, predicted):
    """Score one subject. Positive ME indicates overestimation.

    SDE follows the original implementation and uses the population standard
    deviation of this subject's prediction errors (ddof=0).
    """
    error = predicted - actual
    # NumPy reports NaN for zero variance. Avoid its singleton covariance warning.
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.corrcoef(predicted, actual)[0, 1] if len(error) > 1 else np.nan
    return dict(ME=error.mean(), MAE=np.abs(error).mean(), SDE=error.std(ddof=0),
                R=r, RMSE=np.sqrt(np.mean(error ** 2)))


def _compare(scores, reference):
    """Compare scores at the precision of Table 10 and retain both sets of values."""
    reference = reference.loc[
        reference["dataset"].eq(scores["dataset"].iat[0]) & reference["model"].isin(scores["model"]),
        [*_REFERENCE_KEY, "value"],
    ].rename(columns={"value": "reference"})
    if reference.duplicated(_REFERENCE_KEY).any():
        raise ValueError("Duplicate Table 10 reference key")
    result = scores.merge(reference, on=_REFERENCE_KEY, how="left", validate="one_to_one")
    # Leave the comparison blank for PPG-BP because Table 10 omits its R value.
    omitted = result["dataset"].eq("ppg-bp") & result["metric"].eq("R")
    _check_numbers(result.loc[~omitted], ["reference"])
    result["reference"] = result["reference"].mask(omitted)
    result["difference"] = result["value"] - result["reference"]
    result["match"] = result["difference"].abs().le(0.0005001).astype("boolean").mask(omitted)
    return result


def evaluate(observations, predictions, *, scope, reference=None):
    """Return aggregate scores for pandas tables, optionally compared to Table 10.

    Predictions may cover more windows than a subset. Every supplied model
    must cover both targets exactly once per selected observation. Archive
    slots distinguish the two predictions for a window without identifying
    which feature batch produced either prediction.
    """
    if scope not in ("paper", "subset"):
        raise ValueError("Expected scope paper or subset")
    if reference is not None and scope != "paper":
        raise ValueError("--reference requires --scope paper")
    for frame, columns in [(observations, _OBSERVATIONS), (predictions, _PREDICTIONS)]:
        missing = set(columns).difference(frame.columns)
        if missing:
            raise ValueError(f"Missing columns: {', '.join(sorted(missing))}")
    if ("batch" in predictions) == ("prediction_slot" in predictions):
        raise ValueError("Predictions must include exactly one of batch and prediction_slot")
    key = "batch" if "batch" in predictions else "prediction_slot"
    dataset, windows = _check_cohort(observations, scope, key)
    _check_keys(predictions, dataset, key, ("model", "target"))
    _check_numbers(predictions, ["prediction"])
    if not predictions["model"].isin(MODELS).all():
        raise ValueError("Unknown TML model")
    if (not predictions["target"].isin(_TARGETS).all()
            or not predictions.groupby("model", observed=True)["target"].nunique().eq(2).all()):
        raise ValueError("Each model must supply both SBP and DBP")

    if key == "prediction_slot":
        # Both slots share the same window labels. Slots 0 and 1 preserve
        # row order alone, so we cannot pick the later prediction to score
        # the deduplicated version.
        labels = observations[[*_WINDOW, "sbp", "dbp"]].drop_duplicates()
        observations = labels.merge(pd.DataFrame({"prediction_slot": [0, 1]}), how="cross")
    subjects = observations.groupby("subject_id", observed=True).indices
    keys = pd.MultiIndex.from_frame(observations[[*_WINDOW, key]])
    rows = []
    for (model, target), group in predictions.groupby(["model", "target"], observed=True):
        if scope == "paper" and len(group) != len(keys):
            raise ValueError("Paper predictions must cover exactly the observation keys")
        # Align by window and batch or slot. Reindexing drops extra predictions
        # in subset mode and exposes missing predictions as NaN.
        aligned = group.set_index([*_WINDOW, key])["prediction"].reindex(keys)
        if aligned.isna().any():
            raise ValueError(f"Missing {model} {target} prediction for a selected observation")
        actual = observations[target.lower()].to_numpy(dtype=float)
        predicted = aligned.to_numpy(dtype=float)
        # Give each subject equal weight regardless of window count. If R is
        # undefined, count and mean skip that subject for R alone.
        scores = pd.DataFrame([_scores(actual[i], predicted[i]) for i in subjects.values()])
        for metric, values in scores.items():
            rows.append(dict(
                dataset=dataset, scope=scope, prediction_key=key, model=model, target=target,
                rows=len(keys), windows=windows, subjects=len(subjects),
                n_subjects=values.count(), metric=metric, value=values.mean(),
            ))
    result = pd.DataFrame(rows)
    return _compare(result, reference) if reference is not None else result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observations", type=Path, help="External TML feature Parquet file")
    parser.add_argument("predictions", type=Path,
                        help="SBP and DBP Parquet predictions keyed by batch or prediction_slot")
    parser.add_argument("--scope", required=True, choices=("paper", "subset"))
    parser.add_argument("--reference", type=Path, help="Table 10 reference CSV (paper scope only)")
    parser.add_argument("--output", type=Path, help="New aggregate CSV file (default stdout)")
    args = parser.parse_args(argv)
    if args.reference and args.scope != "paper":
        parser.error("--reference requires --scope paper")
    try:
        observations = pd.read_parquet(args.observations, columns=_OBSERVATIONS)
        predictions = pd.read_parquet(args.predictions)
        reference = (pd.read_csv(args.reference, usecols=[*_REFERENCE_KEY, "value"])
                     if args.reference else None)
        scores = evaluate(observations, predictions, scope=args.scope, reference=reference)
        count = scores["model"].nunique()
        if count < len(MODELS):
            print(f"Scoring {count} of {len(MODELS)} models, both targets.", file=sys.stderr)
        scores.to_csv(args.output or sys.stdout, mode="x", index=False)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
