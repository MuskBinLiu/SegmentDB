"""Run one SegmentDB layer with spark-submit or python -m segmentdb.warehouse."""

import argparse

from pyspark.sql import Observation, SparkSession, functions as F

from segmentdb.analysis import correlations
from segmentdb.bp import extract_bp
from segmentdb.distributions import (
    bucket_segments, histogram, representative_segments, subject_statistics, table3,
)
from segmentdb.evaluation import evaluate_predictions
from segmentdb.ingest import load_mimic, load_recordings, load_vitaldb
from segmentdb.preprocessing import SOURCES
from segmentdb.pwa import extract_pulse_features, extract_pulses
from segmentdb.segmentation import from_legacy_segments, segment_recordings
from segmentdb.spark_features import describe_segments, hrv_features, statistics
from segmentdb.subsets import QUALITY, high_quality, quality_report, subject_cohort


EXTRACTION = {
    "stats": statistics,
    "hrv": hrv_features,
    "bp": extract_bp,
    "pulses": extract_pulses,
    "pulse-features": extract_pulse_features,
    "features": describe_segments,
}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    jobs = parser.add_subparsers(dest="job", required=True)

    def job(name, help_text, sources=SOURCES):
        command = jobs.add_parser(name, help=help_text)
        command.add_argument("dataset", choices=sources)
        command.add_argument("input", help="Input file or directory visible to Spark")
        command.add_argument("output", help="New Parquet directory")
        return command

    segment = job("segment", "Build aligned 100 Hz windows from CSV")
    segment.add_argument("--layout", choices=("indexed", "recordings", "mimic-iii", "vitaldb"),
                         default="indexed")
    order = segment.add_mutually_exclusive_group()
    order.add_argument("--order-col", default="index", help="Numeric order in each file")
    order.add_argument("--file-order", action="store_true", help="Read complete ordered CSV files")
    segment.add_argument("--pattern", help="Waveform filename glob for recordings layout")
    segment.add_argument("--subject-col", help="Optional subject column for recordings layout")
    segment.add_argument("--window-seconds", type=int, default=30)

    job("import-segments", "Read original 100 Hz *_ws Parquet windows", QUALITY)
    for stage, description, datasets in (
        ("stats", "Signal quality and BP statistics", SOURCES),
        ("hrv", "Standalone 0.5–8 Hz HRV and BP extraction", QUALITY),
        ("bp", "Standalone AMPD pressure extraction", ("vitaldb", "mimic-iii")),
        ("pulses", "Select and store representative PPG beats", SOURCES),
        ("pulse-features", "Extract PPG, VPG and APG descriptors from pulses", SOURCES),
        ("features", "Combined signal, BP and pulse features", SOURCES),
    ):
        stage_job = job(stage, description, datasets)
        stage_job.add_argument("--partitions", type=int, help="Redistribute windows across workers")
        stage_job.add_argument("--processed", help="Skip window keys present in this earlier output")
        if stage == "features":
            stage_job.add_argument("--hrv", action="store_true", help="Use combined-job HRV")

    select = job("select", "Apply Table 4 thresholds and optional cohort criteria", QUALITY)
    select.add_argument("--profile", choices=("paper", "cluster"), default="paper")
    select.add_argument("--window-seconds", type=int, default=30)
    select.add_argument("--min-sbp-std", type=float, help="Within-window SBP SD in mmHg")
    select.add_argument("--min-subject-sbp-std", type=float,
                        help="Between-window SBP SD in mmHg, requires subject_id")
    select.add_argument("--where", help="Additional Spark SQL predicate before cohort selection")

    job("summary", "Count recordings, windows and quality indicators")
    job("subjects", "Per-subject BP distributions for Figure A2", QUALITY)
    job("table3", "Dataset and subject summary for Table 3", QUALITY)
    hist = job("histogram", "Histogram a signal feature or BP median", QUALITY)
    hist.add_argument("--feature", required=True)
    hist.add_argument("--bins", type=int, default=50)
    buckets = job("buckets", "Bucket waveforms by SNR or AC for inspection", QUALITY)
    buckets.add_argument("--feature", default="ppg_ypeak")
    buckets.add_argument("--examples", type=int, help="Keep up to N examples per valid bucket")
    correlate = job("correlate", "Calculate BP correlations by segment or subject", QUALITY)
    correlate.add_argument("--level", choices=("segment", "subject"), default="segment")
    correlate.add_argument("--features", nargs="+", help="Default: available HRV columns")
    evaluate = job("evaluate", "Score model prediction pairs")
    evaluate.add_argument("--level", choices=("segment", "subject"), default="segment")

    args = parser.parse_args(argv)
    if args.job == "segment":
        if args.layout in ("mimic-iii", "vitaldb") and args.dataset != args.layout:
            parser.error(f"--layout {args.layout} requires the {args.layout} dataset")
        if (args.subject_col or args.pattern) and args.layout != "recordings":
            parser.error("--subject-col and --pattern require --layout recordings")
        if args.layout == "indexed" and (args.order_col != "index" or args.file_order):
            parser.error("Indexed input requires the index column")
        if args.file_order:
            args.order_col = None
    if args.job == "select" and args.profile == "cluster" and args.window_seconds != 30:
        parser.error("The original cluster SQL does not check window length")
    if args.job == "features" and args.dataset == "ppg-bp" and args.hrv:
        parser.error("The 2.1-second PPG-BP clips are excluded from HRV analysis")
    return args


def _samples(spark, args):
    if args.layout == "mimic-iii":
        return load_mimic(spark, args.input, order_col=args.order_col)
    if args.layout == "vitaldb":
        return load_vitaldb(spark, args.input, order_col=args.order_col)
    if args.layout == "recordings":
        return load_recordings(spark, args.input, args.dataset,
                               order_col=args.order_col, subject_col=args.subject_col,
                               pattern=args.pattern or "*.csv")
    return spark.read.csv(args.input, header=True, mode="FAILFAST", enforceSchema=False)


def transform(spark, args):
    """Construct one distributed job. Its only inputs are the named files."""
    dataset = args.dataset
    if args.job == "segment":
        return segment_recordings(_samples(spark, args), dataset,
                                  window_seconds=args.window_seconds)

    rows = spark.read.parquet(args.input)
    if args.job == "import-segments":
        return from_legacy_segments(rows, dataset)
    if args.job in EXTRACTION:
        if args.processed:
            # The cluster jobs skip processed files. Match full window keys
            # so a partially written recording can still be completed.
            keys = ["dataset", "subject_seg_id", "window_id"]
            if args.job == "pulse-features" and "dataset" not in rows.columns:
                rows = rows.withColumn("dataset", F.lit(dataset))
            done = spark.read.parquet(args.processed).select(*keys)
            rows = rows.join(done, keys, "left_anti")
        opts = {"hrv": args.hrv} if args.job == "features" else {}
        return EXTRACTION[args.job](rows, dataset, partitions=args.partitions, **opts)
    if args.job == "summary":
        return quality_report(rows, dataset)
    if args.job == "subjects":
        return subject_statistics(rows, dataset)
    if args.job == "table3":
        return table3(rows, dataset)
    if args.job == "histogram":
        return histogram(rows, dataset, args.feature, bins=args.bins)
    if args.job == "buckets":
        grouped = bucket_segments(rows, dataset, args.feature)
        if args.examples is not None:
            return representative_segments(grouped, args.feature, n=args.examples)
        return grouped
    if args.job == "evaluate":
        return evaluate_predictions(rows.where(rows.dataset == dataset), level=args.level)
    if args.job == "correlate":
        return correlations(rows.where(rows.dataset == dataset),
                            level=args.level, features=args.features)

    rows = high_quality(rows, dataset, window_seconds=args.window_seconds, profile=args.profile,
                        min_sbp_std=args.min_sbp_std)
    if args.where:
        rows = rows.where(args.where)
    if args.min_subject_sbp_std is not None:
        rows = subject_cohort(rows, dataset, min_sbp_std=args.min_subject_sbp_std)
    return rows


def run(spark, args):
    # Partition discovery must preserve recording keys such as "0001".
    spark.conf.set("spark.sql.sources.partitionColumnTypeInference.enabled", "false")
    rows = transform(spark, args)
    if args.job in ("summary", "correlate", "histogram", "subjects", "table3", "evaluate"):
        rows.write.parquet(args.output)
    else:
        # Count in the write pass. An empty partitioned write otherwise leaves
        # no Parquet schema for the next job to discover.
        observed = Observation()
        key = args.feature + "_buckets" if args.job == "buckets" else "subject_seg_id"
        output = rows.repartition(key).observe(observed, F.count("*").alias("windows"))
        output.write.partitionBy(key).parquet(args.output)
        if not observed.get["windows"]:
            rows.limit(0).write.mode("append").parquet(args.output)


def main():
    args = parse_args()
    spark = SparkSession.builder.appName(f"SegmentDB {args.job} {args.dataset}").getOrCreate()
    try:
        run(spark, args)
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
