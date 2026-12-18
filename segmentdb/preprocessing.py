"""Window preparation shared by the six SegmentDB data sources."""

import numpy as np
from scipy import signal

from .features import describe_segment
from .pulse import describe_pulse

# Re-export the original names here. TML can import sources directly without
# loading the signal processing modules.
from .sources import SOURCES, Source


def prepare_window(dataset, *channels):
    """Convert one window in source column order to 100 Hz and mmHg.

    PPG-BP has one cuff label pair per clip. The other sources have
    synchronous waveforms. Invalid samples remain visible to quality checks.
    """
    source = SOURCES[dataset]
    if len(channels) != len(source.columns):
        raise ValueError(f"Expected {source.columns} for {dataset}")
    arrays = [np.asarray(channel, dtype=float) for channel in channels]
    if any(a.ndim != 1 for a in arrays):
        raise ValueError("Each channel must be a one-dimensional array")
    n = len(arrays[0])
    count = n * 100 // source.fs
    if not count or n > source.samples:
        raise ValueError("Input must fit in one window and yield at least one sample")
    if dataset == "ppg-bp" and n != source.samples:
        raise ValueError("Expected one 2.1-second PPG-BP clip")
    names = ("ppg", "abp") if len(channels) == 2 else ("ppg", "sbp", "dbp")
    result = {}
    for name, values in zip(names, arrays):
        if dataset == "ppg-bp" and name != "ppg":
            labels = np.unique(values[np.isfinite(values)])
            if len(labels) != 1:
                raise ValueError(f"Expected a single {name} reading per PPG-BP clip")
            result[name] = labels
            continue
        if len(values) != n:
            raise ValueError("Waveforms must be aligned before segmentation")
        if dataset == "bcg" and name == "abp":
            values = values * 100  # reBAP is stored in units of 100 mmHg.
        if source.fs != 100:
            # As in the original FFT resampling jobs, a gap invalidates the window.
            values = (signal.resample(values, count) if np.isfinite(values).all()
                      else np.full(count, np.nan))
        if dataset in ("mimic-iii", "queensland", "ring-bp-dynamic"):
            values = np.round(values, 5)
        result[name] = values
    return result


def process_window(dataset, *channels, hrv=False, seed=0):
    """Build one feature row. The Spark job adds recording and window IDs."""
    data = prepare_window(dataset, *channels)
    row = extract_features(dataset, data, hrv=hrv, seed=seed)
    row.update(encode_window(data))
    return row


def encode_window(data):
    """Serialize the aligned channels for the segment layer."""
    row = {}
    for name, samples in data.items():
        row[name] = "|".join(map(str, samples))
        row[f"{name}_length"] = len(samples)
    return row


def extract_features(dataset, data, *, hrv=False, seed=0):
    """Compute descriptors directly on an already segmented 100 Hz window."""
    row = describe_segment(**data, high_hz=8 if dataset == "vitaldb" else 5)
    pulse_input = data["ppg"][::-1] if dataset == "ring-bp-dynamic" else data["ppg"]
    row.update(describe_pulse(pulse_input, seed=seed, short_clip=dataset == "ppg-bp"))
    if hrv:
        from .hrv import describe_hrv

        indices = row["ppg_valley_idxs"]
        valleys = np.fromstring(indices, dtype=int, sep="|") if indices else []
        row.update(describe_hrv(valleys))
    return row
