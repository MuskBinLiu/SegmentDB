"""Single-pass compatibility entry point for indexed recordings.

Use segmentdb.warehouse to run the Spark jobs independently on stored layers.
"""

import argparse

from pyspark.sql import SparkSession

from .preprocessing import SOURCES
from .segmentation import segment_recordings
from .spark_features import describe_segments
from .subsets import QUALITY, high_quality


def build_segments(frame, dataset, *, hrv=False):
    """Run both Spark transformations with the original single-job schema."""
    windows = segment_recordings(frame, dataset)
    rows = describe_segments(windows, dataset, hrv=hrv)
    return rows.drop("dataset", "subject_id")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=SOURCES)
    parser.add_argument("input", help="Header CSV file or directory")
    parser.add_argument("output", help="New Parquet output directory")
    parser.add_argument("--hrv", action="store_true", help="Include heart rate variability")
    parser.add_argument("--high-quality", action="store_true", help="Apply Table 4 filters")
    args = parser.parse_args()
    if args.high_quality and args.dataset not in QUALITY:
        parser.error("Table 4 has no thresholds for PPG-BP clips")
    spark = SparkSession.builder.appName("SegmentDB").getOrCreate()
    try:
        frame = spark.read.csv(args.input, header=True, mode="FAILFAST")
        rows = build_segments(frame, args.dataset, hrv=args.hrv)
        if args.high_quality:
            rows = high_quality(rows, args.dataset)
        rows.write.partitionBy("subject_seg_id").parquet(args.output)
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
