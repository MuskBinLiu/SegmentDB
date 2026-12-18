"""Spark distribution and bucket jobs for Table 3 and Figures 4, 5, A1 and A2."""

import json
from importlib.resources import files
from math import inf

from pyspark.ml.feature import Bucketizer
from pyspark.sql import Window, functions as F

from .subsets import QUALITY, quality_report


def _rows(frame, dataset):
    if dataset not in QUALITY:
        raise ValueError("The distribution study covers the five continuous datasets")
    return frame.where(F.col("dataset") == dataset)


def _valid(feature):
    value = F.col(feature)
    return (value != -99999) & (F.abs(value) < inf)


def _in_range(target):
    bounds = (70, 220) if target == "sbp" else (40, 140)
    return F.col(f"{target}_median").between(*bounds)


def histogram(frame, dataset, feature, *, bins=50):
    """Use the source RDD.histogram job. Only bin boundaries and counts return.

    'bins' is the left edge, as in the plotting notebooks. The final bin is
    closed on the right. Spark collapses constant columns into a single bin.
    """
    if not isinstance(bins, int) or not 1 <= bins <= 10000:
        raise ValueError("Choose between 1 and 10000 histogram bins")
    if feature not in frame.columns:
        raise ValueError(f"Feature not found: {feature}")
    values = _rows(frame, dataset).select(F.col(feature).cast("double").alias(feature))
    values = values.where(_valid(feature))
    if feature in ("sbp_median", "dbp_median"):
        values = values.where(_in_range(feature[:3]))
    data = values.rdd.flatMap(lambda row: row).persist()
    counts = []
    try:
        if not data.isEmpty():
            edges, freq = data.histogram(bins)
            counts = [(dataset, feature, float(a), float(b), int(n))
                      for a, b, n in zip(edges, edges[1:], freq)]
    finally:
        data.unpersist()
    return frame.sparkSession.createDataFrame(
        counts, "dataset string, feature string, bins double, upper double, freq long"
    )


def bucket_splits(dataset, feature):
    """Load the original linear-SNR histogram boundaries or 0.1 AC intervals."""
    if dataset not in QUALITY:
        raise ValueError("No bucket definitions for this dataset")
    channels = ("ppg", "abp") if len(QUALITY[dataset]) == 4 else ("ppg",)
    if feature in (f"{channel}_ypeak" for channel in channels):
        return [-inf, *(i / 10 for i in range(11)), inf]
    snr = json.loads(files("segmentdb").joinpath("snr_splits.json").read_text(encoding="utf-8"))
    if feature not in snr[dataset]:
        raise ValueError("Use *_ypeak or *_snr_linear for a channel present in this dataset")
    return [-inf, *snr[dataset][feature], inf]


def bucket_segments(frame, dataset, feature="ppg_ypeak"):
    """Partition the source waveform rows by quality, preserving review fields."""
    splits = bucket_splits(dataset, feature)
    columns = [
        "dataset", "subject_id", "subject_seg_id", "window_id", "ppg", "abp", "sbp", "dbp",
        "ppg_snr", "ppg_snr_linear", "ppg_ypeak", "ppg_empty_ratio", "ppg_peak_idxs",
        "ppg_valley_idxs", "abp_snr", "abp_snr_linear", "abp_ypeak",
        "sbp_median", "dbp_median", "sbp_idx", "dbp_idx",
    ]
    source = _rows(frame, dataset).select(*[name for name in columns if name in frame.columns])
    # The historical bucketizer keeps an invalid bucket. Nulls and the
    # original sentinel should never be mistaken for a low-quality score.
    source = source.withColumn(
        feature, F.when(_valid(feature), F.col(feature).cast("double")).otherwise(float("nan"))
    )
    return Bucketizer(inputCol=feature, outputCol=feature + "_buckets",
                      splits=splits, handleInvalid="keep").transform(source)


def representative_segments(bucketed, feature="ppg_ypeak", *, n=1, seed=0):
    """Return up to n review examples per nonempty bucket, including waveforms."""
    if not isinstance(n, int) or n < 1:
        raise ValueError("n must be a positive integer")
    rank = Window.partitionBy("dataset", feature + "_buckets").orderBy(
        F.xxhash64("subject_seg_id", "window_id", F.lit(seed)), "subject_seg_id", "window_id"
    )
    return (bucketed.where(_valid(feature))
            .withColumn("sample_rank", F.row_number().over(rank))
            .where(F.col("sample_rank") <= n))


def subject_statistics(frame, dataset):
    """Per-subject SQL counts, means, sample SDs and BP spans for Figure A2.

    Test the bounds on each target independently. The original MIMIC query
    accidentally checked SBP for the upper bound of DBP extrema.
    """
    rows = _rows(frame, dataset).where(F.length(F.trim("subject_id")) > 0)
    metrics = [F.count("*").alias("segments"),
               F.countDistinct("subject_seg_id").alias("recordings")]
    for target in ("sbp", "dbp"):
        value = F.when(_in_range(target), F.col(target + "_median"))
        name = "normal_" + target
        metrics.extend([
            F.count(value).alias(name + "_num"),
            F.mean(value).alias(name + "_mean"),
            F.stddev_samp(value).alias(name + "_std"),
            F.min(value).alias("min_" + name), F.max(value).alias("max_" + name),
            (F.max(value) - F.min(value)).alias(name + "_delta"),
        ])
    return rows.groupBy("dataset", "subject_id").agg(*metrics)


def table3(frame, dataset):
    """Combine the segment and equally weighted subject summaries of Table 3."""
    rows = _rows(frame, dataset)
    counts = quality_report(rows, dataset)
    segment_metrics = []
    subject_metrics = [F.avg("segments").alias("mean_segments_per_subject")]
    for target in ("sbp", "dbp"):
        for stat in ("mean", "std"):
            name = f"normal_{target}_{stat}"
            subject_metrics.extend([
                F.avg(name).alias("subject_" + target + "_" + stat + "_mean"),
                F.stddev_samp(name).alias("subject_" + target + "_" + stat + "_sd"),
            ])
        segment_metrics.extend([
            F.avg(target + "_median").alias("segment_" + target + "_mean"),
            F.stddev_samp(target + "_median").alias("segment_" + target + "_sd"),
        ])
    both = rows.where(_in_range("sbp") & _in_range("dbp")).agg(*segment_metrics)
    people = subject_statistics(rows, dataset).agg(*subject_metrics)
    return (counts.crossJoin(both).crossJoin(people)
            .withColumn("failed_bp", F.col("segments") - F.col("bp_available"))
            .withColumn("failed_pulse_detection", F.col("segments") - F.col("pulse_detected")))
