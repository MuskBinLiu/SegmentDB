"""Replay the two Ring-BP-Dynamic batches from aligned 100 Hz recordings."""

import numpy as np

from .features import _acf_features, _snr, band_pass_filter
from .modeling import PULSE_COLUMNS
from .pulse import _valleys
from .pwa import describe_pwa
from .sources import SOURCES


SOURCE = SOURCES["ring-bp-dynamic"]


def eligible_windows(samples):
    """Yield the original window index, infrared PPG and both median pressures.

    Input rows follow the aligned source channel order. Keep gaps in place
    while partitioning, and evaluate the final partial window if present.
    """
    samples = np.asarray(samples, dtype=float)
    if samples.ndim != 2 or samples.shape[1] != len(SOURCE.columns):
        raise ValueError("Expected three aligned columns: ppg_infrared, sbp, dbp")
    size = SOURCE.samples
    for start in range(0, len(samples), size):
        window = np.round(samples[start:start + size], 5)
        if len(window) <= 27 or not np.isfinite(window).all():
            continue
        ppg, systolic, diastolic = window.T
        sbp, dbp = float(np.median(systolic)), float(np.median(diastolic))
        if not (70 <= sbp <= 220 and 40 <= dbp <= 140) or np.ptp(ppg) == 0:
            continue

        # The historical selection used the linear Welch ratio at 0.5–5 Hz.
        _, ratio = _snr(ppg, SOURCE.fs, 5)
        if ratio is None or not np.isfinite(ratio) or ratio < 3.07:
            continue
        quality = {}
        filtered = band_pass_filter(ppg, fs=SOURCE.fs)
        _acf_features(quality, "ppg", filtered, SOURCE.fs)
        if quality.get("ppg_ypeak", -1) >= 0.6:
            yield start // size, ppg, sbp, dbp


def _features(ppg, choice):
    # Match select_pulse up to the valley detector, then use the saved interval.
    filtered = band_pass_filter((ppg - ppg.mean()) / ppg.std(), a=8, fs=SOURCE.fs)
    valleys = _valleys(filtered, SOURCE.fs)
    if (isinstance(choice, bool) or not isinstance(choice, (int, np.integer))
            or not 0 <= choice < len(valleys) - 1):
        raise ValueError("The saved pulse choice does not fit the detected valleys")
    start, stop = valleys[int(choice):int(choice) + 2]
    beat = filtered[start:stop]
    values = describe_pwa(beat)
    if values["HR"] is None:
        raise ValueError("The saved interval does not contain a usable pulse")
    out = {name: values[name] for name in PULSE_COLUMNS[6:]}

    # The archive rounded both K steps with NumPy. Both batches counted
    # amplitudes at two decimals and normalized an already rounded entropy.
    x = (beat - beat.min()) / np.ptp(beat)
    peak = int(np.argmax(x))
    k = (np.round(x.mean(), 4) - x[0]) / (peak - x[0])
    out["K"] = float(np.round(k, 4))
    _, counts = np.unique(np.round(x, 2), return_counts=True)
    probabilities = counts / float(len(x))
    hx = np.round(-(probabilities * np.log2(probabilities)).sum(), 4)
    out["Hx"] = float(hx)
    out["SEN"] = float(np.round(hx / np.log2(len(counts)), 4))
    return out


def feature_batches(ppg, earlier, later):
    """Apply zero-based valley interval numbers in forward and reverse order.

    Each detector sees the complete window in its own time direction. The
    earlier and later intervals therefore belong to separate valley lists.
    """
    ppg = np.asarray(ppg, dtype=float)
    if ppg.ndim != 1 or len(ppg) <= 27 or not np.isfinite(ppg).all() or np.ptp(ppg) == 0:
        raise ValueError("Expected a finite, nonconstant Ring-BP-Dynamic PPG window")
    return _features(ppg, earlier), _features(ppg[::-1], later)
