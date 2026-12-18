"""Partition-wise feature extraction over the stored SegmentDB windows."""

from functools import partial

import numpy as np
from pyspark.sql import functions as F

from .features import FEATURE_TYPES, describe_segment
from .hrv import HRV_TYPES, describe_hrv
from .preprocessing import extract_features
from .pulse import PULSE_TYPES
from .segmentation import channel_names, segment_schema


def _process_partition(records, *, dataset, fields, job, hrv):
    """Stream one window at a time, retaining its waveforms and keys."""
    channels = channel_names(dataset)
    for record in records:
        data = {}
        for name in channels:
            values = np.asarray(record[name].split("|"), dtype=float)
            if values.size != record[f"{name}_length"]:
                raise ValueError(f"Stored {name} sample count does not match its length")
            data[name] = values
        if job == "features":
            features = extract_features(
                dataset, data, hrv=hrv,
                seed=f"{dataset}|{record.subject_seg_id}|{record.window_id}",
            )
        else:
            # All five standalone HRV jobs use 0.5–8 Hz. The statistics jobs
            # use 0.5–5 Hz except VitalDB, including for ABP beat detection.
            cutoff = 8 if job == "hrv" or dataset == "vitaldb" else 5
            features = describe_segment(**data, high_hz=cutoff)
            if job == "hrv":
                indices = features["ppg_valley_idxs"]
                valleys = np.fromstring(indices, dtype=int, sep="|") if indices else []
                features.update(describe_hrv(valleys))
        yield tuple(record) + tuple(features[name] for name in fields)


def describe_segments(segments, dataset, *, hrv=False, partitions=None):
    """Attach the feature layer without resampling a second time.

    Use the Parquet input partitions by default. An explicit repartition
    spreads long recordings across workers by both recording and window.
    """
    return _extract(segments, dataset, "features", hrv, partitions)


def statistics(segments, dataset, *, partitions=None):
    """Run the statistics job without calling the representative pulse detector."""
    return _extract(segments, dataset, "stats", False, partitions)


def hrv_features(segments, dataset, *, partitions=None):
    """Run the independent HRV job on raw 100 Hz segments, retaining BP labels."""
    if dataset == "ppg-bp":
        raise ValueError("Short PPG-BP clips are excluded from HRV analysis")
    return _extract(segments, dataset, "hrv", True, partitions)


def _extract(segments, dataset, job, hrv, partitions):
    schema = segment_schema(dataset)
    windows = segments.filter(F.col("dataset") == dataset).select(*schema.names)
    if partitions is not None:
        if partitions < 1:
            raise ValueError("partitions must be positive")
        windows = windows.repartition(partitions, "subject_seg_id", "window_id")
    fields = dict(FEATURE_TYPES)
    if job == "features":
        fields.update(PULSE_TYPES)
    if hrv:
        fields.update(HRV_TYPES)
    types = {str: "string", int: "long", float: "double"}
    for name, dtype in fields.items():
        schema.add(name, types[dtype])
    process = partial(_process_partition, dataset=dataset, fields=tuple(fields), job=job, hrv=hrv)
    return segments.sparkSession.createDataFrame(windows.rdd.mapPartitions(process), schema)
