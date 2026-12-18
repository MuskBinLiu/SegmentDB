"""Build SegmentDB feature rows from aligned, indexed CSV recordings."""

import argparse

import numpy as np
import pandas as pd
from pyspark.sql import SparkSession, functions as F, types as T

from .features import FEATURE_TYPES
from .hrv import HRV_TYPES
from .preprocessing import SOURCES, process_window
from .pulse import PULSE_TYPES


# Table 4: PPG SNR (dB), PPG autocorrelation, optional ABP SNR and AC.
QUALITY = {
    "mimic-iii": (11.34, 0.7, 9.90297, 0.4),
    "vitaldb": (1.6532, 0.6, 27.5, 0.5),
    "bcg": (2.955, 0.2, 3.059, 0.2),
    "ring-bp-dynamic": (3.07, 0.6),
    "queensland": (7.923, 0.6),
}


def high_quality(frame, dataset):
    """Select complete, high-quality segments with in-range median BP."""
    if dataset not in QUALITY:
        raise ValueError("Table 4 has no thresholds for PPG-BP clips")
    snr, ac, *abp = QUALITY[dataset]
    condition = (
        f"ppg_length = 3000 AND ppg_empty_ratio = 0 "
        f"AND ppg_snr >= {snr} AND ppg_ypeak >= {ac} "
        "AND sbp_median BETWEEN 70 AND 220 AND dbp_median BETWEEN 40 AND 140"
    )
    if abp:
        condition += (f" AND abp_empty_ratio = 0 AND abp_snr >= {abp[0]}"
                      f" AND abp_ypeak >= {abp[1]}")
    else:
        condition += " AND sbp_empty_ratio = 0 AND dbp_empty_ratio = 0"
    return frame.where(condition)


def _schema(dataset, hrv):
    fields = {"subject_seg_id": str, "window_id": int}
    names = ("ppg", "abp") if len(SOURCES[dataset].columns) == 2 else ("ppg", "sbp", "dbp")
    for name in names:
        fields[name] = str
        fields[f"{name}_length"] = int
    fields.update(FEATURE_TYPES)
    fields.update(PULSE_TYPES)
    if hrv:
        fields.update(HRV_TYPES)
    types = {str: T.StringType(), int: T.LongType(), float: T.DoubleType()}
    return T.StructType([T.StructField(k, types[v]) for k, v in fields.items()])


def build_segments(frame, dataset, *, hrv=False):
    """Group by recording and zero-based sample index, independent of file order."""
    source = SOURCES[dataset]
    schema = _schema(dataset, hrv)
    sample_index = F.col("index").cast("string")
    indexed = frame.select(
        F.col("subject_seg_id").cast("string"),
        F.when(sample_index.rlike("^[0-9]+$"), sample_index.cast("long")).alias("index"),
        *(F.col(name).cast("double").alias(name) for name in source.columns),
    ).withColumn("window_id", F.expr(f"`index` DIV {source.samples}"))

    def process_signal(key, pdf):
        recording, window = key
        if pd.isna(recording) or not recording.strip() or pd.isna(window) or window < 0:
            raise ValueError("Missing recording identifier or invalid sample index")
        pdf = pdf.sort_values("index")
        expected = int(window) * source.samples + np.arange(len(pdf))
        if not np.array_equal(pdf["index"].values, expected):
            raise ValueError("Expected consecutive, unique sample indices within a window")
        if dataset == "ppg-bp" and (window != 0 or len(pdf) != source.samples):
            raise ValueError("Use one recording ID per 2.1-second PPG-BP clip")
        if len(pdf) * 100 < source.fs:
            return pd.DataFrame(columns=schema.names)
        channels = [pdf[name].to_numpy(dtype=float) for name in source.columns]
        row = process_window(dataset, *channels, hrv=hrv, seed=f"{dataset}|{recording}|{window}")
        row.update(subject_seg_id=recording, window_id=int(window))
        return pd.DataFrame([row], columns=schema.names)

    return indexed.groupBy("subject_seg_id", "window_id").applyInPandas(
        process_signal, schema=schema
    )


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
