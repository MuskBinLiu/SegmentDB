"""Partition-wise AMPD blood pressure jobs for MIMIC-III and VitalDB.

Adapted from pyspark_mimic_extract_bp.py and pyspark_vital_extract_bp.py.
These jobs locate extrema in the stored ABP waveform itself. The general
feature job uses a separate, frequency-guided detector on filtered ABP.
"""

from functools import partial

import numpy as np
from scipy import signal

from .features import FEATURE_TYPES, _pressure_stats, describe_segment


_NFFT = {"mimic-iii": 4096, "vitaldb": 8192}
_BP_FIELDS = {
    "abp_snr_linear": float,
    **{k: v for k, v in FEATURE_TYPES.items() if k.startswith(("sbp_", "dbp_"))},
}
_MIMIC_FIELDS = (
    "ppg_valley_num", "ppg_snr_linear", "ppg_ac", "ppg_dc", "ppg_snr_high",
    "ppg_snr_low", "ppg_psd_skew", "ppg_psd_kurt", "ppg_avgperiods",
    "ppg_ypeak", "ppg_stdperiods", "ppg_stdpeaks",
)


def ampd_peaks(samples):
    """Find strict maxima common to all scales selected by the original AMPD job."""
    x = np.asarray(samples, dtype=float)
    if x.ndim != 1:
        raise ValueError("Expected one waveform")
    if x.size < 3 or not np.isfinite(x).all() or np.ptp(x) == 0:
        return np.empty(0, dtype=int)

    # Vectorize the original inner sample loop, keeping only one scale in memory.
    def maxima(k):
        middle = x[k:-k]
        return (middle > x[:-2 * k]) & (middle > x[2 * k:])

    counts = [np.count_nonzero(maxima(k)) for k in range(1, x.size // 2 + 1)]
    # The cluster implementation uses the zero-based argmax as its radius.
    # Always test the first scale, even when that argmax is zero.
    radius = max(1, int(np.argmax(counts)))
    peaks = np.flatnonzero(maxima(1)) + 1
    for k in range(2, radius + 1):
        peaks = peaks[(peaks >= k) & (peaks < x.size - k)]
        peaks = peaks[(x[peaks] > x[peaks - k]) & (x[peaks] > x[peaks + k])]
        if not peaks.size:
            break
    return peaks


def describe_bp(abp, dataset):
    """Return AMPD indices, pressures in mmHg and their population statistics."""
    if dataset not in _NFFT:
        raise ValueError("The AMPD jobs support mimic-iii and vitaldb")
    data = np.asarray(abp, dtype=float)
    if data.ndim != 1 or data.size > 3000:
        raise ValueError("Expected one ABP window of up to 3000 samples")
    out = dict.fromkeys(_BP_FIELDS)
    if data.size < 3 or not np.isfinite(data).all():
        return out
    if dataset == "mimic-iii":
        data = np.round(data, 3)
    for name, waveform in (("sbp", data), ("dbp", -data)):
        idx = ampd_peaks(waveform)
        if idx.size:
            _pressure_stats(out, name, data[idx], idx)
        else:
            out[f"{name}_nums"] = 0

    # Both segmenters store 100 Hz samples. Use that rate for both FFT grids.
    freq, power = signal.welch(data - data.mean(), fs=100, window="hann",
                               nfft=_NFFT[dataset], nperseg=min(256, data.size))
    lo, hi = np.searchsorted(freq, [0.5, 5]) + 1
    noise = power[:lo].sum() + power[hi:-1].sum()
    if noise > 0:
        out["abp_snr_linear"] = float(power[lo:hi].sum() / noise)
    return out


def _process_partition(records, *, dataset, fields):
    for row in records:
        abp = np.asarray(row.abp.split("|"), dtype=float)
        if abp.size != row.abp_length or abp.size != row.ppg_length:
            raise ValueError("Expected aligned PPG and ABP windows")
        out = describe_bp(abp, dataset)
        if dataset == "mimic-iii":
            ppg = np.asarray(row.ppg.split("|"), dtype=float)
            if ppg.size != abp.size:
                raise ValueError("Stored PPG length does not match its sample count")
            quality = describe_segment(np.round(ppg, 3))
            out.update({key: quality[key] for key in _MIMIC_FIELDS})
        yield tuple(row) + tuple(out[key] for key in fields)


def extract_bp(segments, dataset, *, partitions=None):
    """Run the dataset-specific AMPD job over an existing 100 Hz segment layer."""
    from .segmentation import segment_schema

    if dataset not in _NFFT:
        raise ValueError("The AMPD jobs support mimic-iii and vitaldb")
    schema = segment_schema(dataset)
    windows = segments.where(segments.dataset == dataset).select(*schema.names)
    if partitions is not None:
        if partitions < 1:
            raise ValueError("partitions must be positive")
        windows = windows.repartition(partitions, "subject_seg_id", "window_id")
    fields = _BP_FIELDS.copy()
    if dataset == "mimic-iii":
        fields.update({key: FEATURE_TYPES[key] for key in _MIMIC_FIELDS})
    types = {str: "string", int: "long", float: "double"}
    for key, dtype in fields.items():
        schema.add(key, types[dtype])
    process = partial(_process_partition, dataset=dataset, fields=tuple(fields))
    return segments.sparkSession.createDataFrame(windows.rdd.mapPartitions(process), schema)
