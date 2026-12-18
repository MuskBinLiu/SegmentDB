"""Train one Table 10 model family and write held-out predictions for Spark."""

import argparse
from pathlib import Path

import pandas as pd

from segmentdb.modeling import MODELS, fit_predict, read_pulses


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pulses", help="VitalDB or combined pulse-feature Parquet path")
    parser.add_argument("output", type=Path, help="New local directory for predictions")
    parser.add_argument("--external", action="append", default=[], metavar="PATH",
                        help="Additional non-VitalDB pulse-feature Parquet path. May be repeated.")
    parser.add_argument("--model", choices=MODELS, default="linear_regression")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tune", action="store_true", help="Run the model's original search stages")
    parser.add_argument("--subject-preprocessing", action="store_true",
                        help="Use the held-out subject's feature distribution as in the research scripts")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output directory")

    frames = [read_pulses(args.pulses)]
    for path in args.external:
        extra = read_pulses(path)
        if extra["dataset"].eq("vitaldb").any():
            parser.error("--external accepts only non-VitalDB datasets")
        frames.append(extra)
    frame = pd.concat(frames, ignore_index=True) if args.external else frames[0]
    del frames
    predictions = fit_predict(
        frame, model=args.model, seed=args.seed, tune=args.tune,
        subject_preprocessing=args.subject_preprocessing,
    )
    args.output.mkdir(parents=True)
    predictions.to_parquet(args.output / "predictions.parquet", index=False)


if __name__ == "__main__":
    main()
