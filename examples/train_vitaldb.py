"""Fit SBP and DBP models on VitalDB and export Spark or external TML predictions."""

import argparse
from pathlib import Path

import pandas as pd

from segmentdb.modeling import MODELS, fit_predict, read_pulses


def main(argv=None):
    """Load features, fit separate SBP and DBP regressors and export predictions."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pulses", help="VitalDB or combined pulse-feature Parquet path")
    parser.add_argument("output", type=Path, help="New local directory for predictions")
    parser.add_argument("--external", action="append", default=[], metavar="PATH",
                        help="Additional non-VitalDB pulse-feature Parquet path. May be repeated.")
    parser.add_argument("--model", choices=(*MODELS, "all"), default="linear_regression",
                        help="One regressor or all 11 families with --tml")
    parser.add_argument("--tml", action="store_true",
                        help="Write one <dataset>.parquet per external cohort for evaluate_tml.py")
    parser.add_argument("--split", choices=("seeded", "original"),
                        help="VitalDB subject split. Defaults to original_split with --tml, seeded otherwise.")
    parser.add_argument("--seed", type=int, default=0, help="Estimator, search and seeded split random state")
    parser.add_argument("--tune", action="store_true", help="Run the model's original search stages")
    parser.add_argument("--subject-preprocessing", action="store_true",
                        help="Use the held-out subject's feature distribution as in the research scripts")
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error("Choose a new output directory")
    if args.tml and args.subject_preprocessing:
        parser.error("--tml requires training-only preprocessing")
    if args.model == "all" and not args.tml:
        parser.error("--model all requires --tml")

    # TML defaults to the saved VitalDB assignments. A missing original_split
    # raises an error to prevent silent changes to the study's subject groups.
    split = args.split or ("original" if args.tml else "seeded")
    frames = [read_pulses(args.pulses, original_split=split == "original", tml=args.tml)]
    # Every --external input is held out, regardless of its own split labels.
    for path in args.external:
        extra = read_pulses(path, tml=args.tml)
        if extra["dataset"].eq("vitaldb").any():
            parser.error("--external accepts only non-VitalDB datasets")
        frames.append(extra)
    frame = pd.concat(frames, ignore_index=True) if args.external else frames[0]
    del frames
    models = MODELS if args.model == "all" else (args.model,)
    results = [
        fit_predict(frame, model=model, seed=args.seed, tune=args.tune,
                    subject_preprocessing=args.subject_preprocessing, split=split, tml=args.tml)
        for model in models
    ]
    args.output.mkdir(parents=True)
    if args.tml:
        # The evaluator reads one cohort at a time. Keep both targets and
        # all models together with the window and batch keys for alignment.
        # The export omits model weights and reference pressures.
        predictions = pd.concat(results, ignore_index=True)
        for dataset, rows in predictions.groupby("dataset", observed=True):
            rows.to_parquet(args.output / f"{dataset}.parquet", index=False)
    else:
        results[0].to_parquet(args.output / "predictions.parquet", index=False)


if __name__ == "__main__":
    main()
