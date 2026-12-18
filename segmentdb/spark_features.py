"""Partition-wise feature extraction over the stored SegmentDB windows."""

from functools import partial

import numpy as np
from pyspark.sql import functions as F

from .features import FEATURE_TYPES
from .hrv import HRV_TYPES
from .preprocessing import extract_features
from .pulse import PULSE_TYPES
from .segmentation import channel_names, segment_schema


def _process_partition(records, *, dataset, fields, hrv):
    """Stream one window at a time, retaining its waveforms and keys."""
    channels = channel_names(dataset)
    for record in records:
        data = {}
        for name in channels:
            values = np.asarray(record[name].split("|"), dtype=float)
            if values.size != record[f"{name}_length"]:
                raise ValueError(f"Stored {name} sample count does not match its length")
            data[name] = values
        features = extract_features(
            dataset, data, hrv=hrv,
            seed=f"{dataset}|{record.subject_seg_id}|{record.window_id}",
        )
        yield tuple(record) + tuple(features[name] for name in fields)


def describe_segments(segments, dataset, *, hrv=False, partitions=None):
    """Attach the feature layer without resampling a second time.

    Use the Parquet input partitions by default. An explicit repartition
    spreads long recordings across workers by both recording and window.
    """
    schema = segment_schema(dataset)
    windows = segments.filter(F.col("dataset") == dataset).select(*schema.names)
    if partitions is not None:
        if partitions < 1:
            raise ValueError("partitions must be positive")
        windows = windows.repartition(partitions, "subject_seg_id", "window_id")
    fields = {**FEATURE_TYPES, **PULSE_TYPES}
    if hrv:
        fields.update(HRV_TYPES)
    types = {str: "string", int: "long", float: "double"}
    for name, dtype in fields.items():
        schema.add(name, types[dtype])
    process = partial(_process_partition, dataset=dataset, fields=tuple(fields), hrv=hrv)
    return segments.sparkSession.createDataFrame(windows.rdd.mapPartitions(process), schema)
