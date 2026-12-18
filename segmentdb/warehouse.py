"""Run one SegmentDB layer with spark-submit or python -m segmentdb.warehouse."""

import argparse

from pyspark.sql import Observation, SparkSession, functions as F

from segmentdb.analysis import correlations
from segmentdb.ingest import load_mimic, load_recordings, load_vitaldb
from segmentdb.preprocessing import SOURCES
from segmentdb.segmentation import segment_recordings
from segmentdb.spark_features import describe_segments
from segmentdb.subsets import QUALITY, high_quality, quality_report, subject_cohort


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
    segment.add_argument("--order-col", default="index", help="Numeric order in each file")
    segment.add_argument("--subject-col", help="Optional subject column for recordings layout")
    segment.add_argument("--window-seconds", type=int, default=30)

    features = job("features", "Extract signal, BP and pulse features by partition")
    features.add_argument("--partitions", type=int, help="Repartition windows before extraction")
    features.add_argument("--hrv", action="store_true", help="Also extract Table 5 features")

    select = job("select", "Apply Table 4 thresholds and optional cohort criteria", QUALITY)
    select.add_argument("--window-seconds", type=int, default=30)
    select.add_argument("--min-sbp-std", type=float, help="Within-window SBP SD in mmHg")
    select.add_argument("--min-subject-sbp-std", type=float,
                        help="Between-window SBP SD in mmHg, requires subject_id")
    select.add_argument("--where", help="Additional Spark SQL predicate before cohort selection")

    job("summary", "Count recordings, windows and quality indicators")
    correlate = job("correlate", "Calculate BP correlations by segment or subject", QUALITY)
    correlate.add_argument("--level", choices=("segment", "subject"), default="segment")
    correlate.add_argument("--features", nargs="+", help="Default: available HRV columns")

    args = parser.parse_args(argv)
    if args.job == "segment":
        if args.layout in ("mimic-iii", "vitaldb") and args.dataset != args.layout:
            parser.error(f"--layout {args.layout} requires the {args.layout} dataset")
        if args.subject_col and args.layout != "recordings":
            parser.error("--subject-col requires --layout recordings")
        if args.layout == "indexed" and args.order_col != "index":
            parser.error("Indexed input requires the index column")
    return args


def _samples(spark, args):
    if args.layout == "mimic-iii":
        return load_mimic(spark, args.input, order_col=args.order_col)
    if args.layout == "vitaldb":
        return load_vitaldb(spark, args.input, order_col=args.order_col)
    if args.layout == "recordings":
        return load_recordings(spark, args.input, args.dataset,
                               order_col=args.order_col, subject_col=args.subject_col)
    return spark.read.csv(args.input, header=True, mode="FAILFAST", enforceSchema=False)


def transform(spark, args):
    """Construct one distributed job. Its only inputs are the named files."""
    dataset = args.dataset
    if args.job == "segment":
        return segment_recordings(_samples(spark, args), dataset,
                                  window_seconds=args.window_seconds)

    rows = spark.read.parquet(args.input)
    if args.job == "features":
        return describe_segments(rows, dataset, hrv=args.hrv, partitions=args.partitions)
    if args.job == "summary":
        return quality_report(rows, dataset)
    if args.job == "correlate":
        return correlations(rows.where(rows.dataset == dataset),
                            level=args.level, features=args.features)

    rows = high_quality(rows, dataset, window_seconds=args.window_seconds,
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
    if args.job in ("summary", "correlate"):
        rows.write.parquet(args.output)
    else:
        # Count in the write pass. An empty partitioned write otherwise leaves
        # no Parquet schema for the next job to discover.
        observed = Observation()
        output = rows.repartition("subject_seg_id").observe(observed, F.count("*").alias("windows"))
        output.write.partitionBy("subject_seg_id").parquet(args.output)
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
