"""Spark segment layer. Adapted from the five cluster segmentation jobs."""

import numpy as np
import pandas as pd
from pyspark.sql import Window, functions as F, types as T

from .preprocessing import SOURCES, encode_window, prepare_window


def channel_names(dataset):
    return ("ppg", "abp") if len(SOURCES[dataset].columns) == 2 else ("ppg", "sbp", "dbp")


def segment_schema(dataset):
    schema = (T.StructType().add("dataset", "string").add("subject_id", "string")
              .add("subject_seg_id", "string").add("window_id", "long"))
    for name in channel_names(dataset):
        schema.add(name, "string").add(f"{name}_length", "long")
    return schema


def segment_recordings(frame, dataset, *, window_seconds=30):
    """Align channels on workers, keeping a single recording window per group.

    The supplied sample index is zero-based within a continuous recording.
    Keep the original time grid, even if the input spans several files.
    A missing whole window does not shift subsequent window IDs.
    """
    source = SOURCES[dataset]
    if type(window_seconds) is not int or not 1 <= window_seconds <= 30:
        raise ValueError("window_seconds must be a whole number from 1 to 30")
    short = dataset == "ppg-bp"
    if short and window_seconds != 30:
        raise ValueError("PPG-BP uses one 2.1-second clip per recording")
    size = source.samples if short else window_seconds * source.fs
    schema = segment_schema(dataset)
    idx = F.col("index").cast("string")
    subject = F.lit(None)
    if "subject_id" in frame.columns:
        name = F.trim(F.col("subject_id").cast("string"))
        subject = F.when(name != "", name)
    indexed = frame.select(
        F.col("subject_seg_id").cast("string"),
        subject.cast("string").alias("subject_id"),
        F.when(idx.rlike("^[0-9]+$"), idx.cast("long")).alias("index"),
        *(F.col(name).cast("double").alias(name) for name in source.columns),
    ).withColumn("window_id", F.expr(f"`index` DIV {size}"))

    def process_signal(key, pdf):
        recording, window = key
        if pd.isna(recording) or not recording.strip() or pd.isna(window):
            raise ValueError("Missing recording identifier or invalid sample index")
        pdf = pdf.sort_values("index")
        expected = int(window) * size + np.arange(len(pdf))
        if not np.array_equal(pdf["index"].values, expected):
            raise ValueError("Expected consecutive, unique sample indices within a window")
        if pdf["subject_id"].nunique(dropna=False) != 1:
            raise ValueError("Conflicting subject IDs within a recording window")
        if short and (window != 0 or len(pdf) != source.samples):
            raise ValueError("Use one recording ID per 2.1-second PPG-BP clip")
        if len(pdf) * 100 < source.fs:
            return pd.DataFrame(columns=schema.names)
        channels = [pdf[name].to_numpy(dtype=float) for name in source.columns]
        row = encode_window(prepare_window(dataset, *channels))
        row.update(dataset=dataset, subject_id=pdf["subject_id"].iloc[0],
                   subject_seg_id=recording, window_id=int(window))
        return pd.DataFrame([row], columns=schema.names)

    segments = indexed.groupBy("subject_seg_id", "window_id").applyInPandas(
        process_signal, schema=schema
    )
    if "subject_id" not in frame.columns:
        return segments
    # Check mapping across windows after reducing samples to one row per window.
    recording = Window.partitionBy("subject_seg_id")
    same = F.col("subject_id").eqNullSafe(F.first("subject_id").over(recording))
    return segments.withColumn(
        "subject_id", F.when(same, F.col("subject_id")).otherwise(
            F.raise_error("Conflicting subject IDs across windows of one recording")
        )
    )
