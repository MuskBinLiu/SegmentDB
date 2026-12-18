"""Signal and blood pressure descriptors for the SegmentDB feature layer.

Spark executors call these per-window functions from segmentdb.spark_features.
See segmentdb.segmentation for the grouped input and segmentdb.subsets for SQL.

The paper's SNR (Eq. 4) is in dB. The original Spark jobs also use a linear
power ratio with different edge bins, retained here as *_snr_linear.
Table 4 AC refers to *_ypeak, the strongest autocorrelation peak. The
separate *_ac columns give the median local peak-to-peak signal amplitude.
"""

import numpy as np
from scipy import interpolate, signal, stats


_NFFT = 4096
_STATS = ("max", "min", "mean", "median", "std", "range")
_QUALITY = (
    "ac", "dc", "snr_high", "snr_low", "psd_skew", "psd_kurt",
    "avgperiods", "ypeak", "stdperiods", "stdpeaks",
)


def _columns(prefix, names):
    return {f"{prefix}_{name}": float for name in names}


FEATURE_TYPES = {
    **_columns("ppg", ("empty_ratio", "minus_ratio", "snr", "snr_linear")),
    "ppg_peak_idxs": str, "ppg_peak_num": int,
    "ppg_valley_idxs": str, "ppg_valley_num": int,
    **_columns("ppg_pulse_width", _STATS),
    **_columns("ppg_raw_amp", _STATS),
    **_columns("ppg_filter_amp", _STATS),
    **_columns("ppg", _QUALITY),
    **_columns("abp", ("empty_ratio", "minus_ratio", "snr", "snr_linear")),
    "sbp_empty_ratio": float, "sbp_idx": str, "sbp_values": str,
    **_columns("sbp", _STATS),
    "sbp_nums": int,
    "dbp_empty_ratio": float, "dbp_idx": str, "dbp_values": str,
    **_columns("dbp", _STATS),
    "dbp_nums": int,
    **_columns("abp_raw_amp", _STATS),
    **_columns("abp", _QUALITY),
    "corr_ppg_abp_raw": float,
    "corr_ppg_abp_filter": float,
}


def _array(values):
    samples = np.asarray(values, dtype=float)
    if samples.ndim != 1:
        raise ValueError("Expected a one-dimensional sequence of samples")
    return samples


def _segment_stats(out, prefix, samples):
    values = samples[np.isfinite(samples)]
    if values.size:
        summary = (
            values.max(), values.min(), values.mean(),
            np.median(values), values.std(), np.ptp(values),
        )
        for key, value in zip(_STATS, summary):
            out[f"{prefix}_{key}"] = float(value)


def band_pass_filter(input_data, order=4, b=0.5, a=5, fs=100):
    """Return a zero-phase Butterworth bandpass filtered waveform."""
    coeffs = signal.butter(order, (b, a), "bandpass", fs=fs)
    return signal.filtfilt(*coeffs, input_data)


def _db(power, noise):
    if power > 0 and noise > 0:
        return float(10 * np.log10(power / noise))
    return None


def _snr(samples, fs, high_hz):
    """Return Eq. 4 in dB and the original linear ratio from one Welch PSD."""
    size = min(256, len(samples))
    freq, power = signal.welch(
        samples - samples.mean(), fs=fs, window="hann", nfft=_NFFT,
        nperseg=size, noverlap=size // 2,
    )
    clean = (0.5 <= freq) & (freq <= 8)
    snr_db = _db(power[clean].sum(), power[~clean].sum())

    # The Spark scripts include the first bin at or above each cutoff
    # in the preceding band and exclude the Nyquist bin.
    low, high = np.searchsorted(freq, [0.5, high_hz]) + 1
    noise = power[:low].sum() + power[high:-1].sum()
    linear = float(power[low:high].sum() / noise) if noise > 0 else None
    return snr_db, linear


def _autocorrelation(samples):
    centered = samples - samples.mean()
    corr = np.correlate(centered, centered, mode="full")[len(samples) - 1:]
    return corr / corr[0] if corr[0] > 0 else np.zeros_like(corr)


def _acf_features(out, prefix, filtered, fs):
    corr = signal.medfilt(np.round(_autocorrelation(filtered), 3), 5)
    peaks, _ = signal.find_peaks(corr, height=0.1, distance=fs // 3)
    if len(peaks) < 3:
        return
    periods = np.diff(peaks, prepend=0)
    q1, q3 = np.percentile(periods, [25, 75])
    margin = (q3 - q1) / 2
    periods = periods[(periods >= q1 - margin) & (periods <= q3 + margin)]
    peak_changes = np.diff(corr[peaks[:4]], prepend=1.0)
    out[f"{prefix}_avgperiods"] = float(round(np.median(periods)))
    out[f"{prefix}_stdperiods"] = float(round(periods.std(), 3))
    out[f"{prefix}_stdpeaks"] = float(round(peak_changes.std(), 3))
    out[f"{prefix}_ypeak"] = float(round(corr[peaks].max(), 2))


def _quality(out, prefix, samples, filtered, fs):
    _acf_features(out, prefix, filtered, fs)
    ranges = [np.ptp(filtered[i:i + fs]) for i in range(0, len(samples), fs)]
    out[f"{prefix}_ac"] = float(round(np.median(ranges)))
    centered = samples - samples.mean()
    power = np.mean(filtered ** 2)
    for band, cutoff in (("high", 0.5), ("low", 5)):
        coeffs = signal.butter(4, cutoff, band + "pass", fs=fs)
        residual = filtered - signal.filtfilt(*coeffs, centered)
        snr = _db(power, np.mean(residual ** 2))
        if snr is not None:
            out[f"{prefix}_snr_{band}"] = round(snr, 2)

    # The quality descriptors use the original 8196-point periodogram.
    _, psd = signal.periodogram(filtered, fs=fs, nfft=8196)
    if np.ptp(psd) > 0:
        psd /= psd.max()
        out[f"{prefix}_psd_skew"] = float(round(stats.skew(psd), 2))
        out[f"{prefix}_psd_kurt"] = float(round(stats.kurtosis(psd), 2))


def _peak_distance(centered, fs):
    """Estimate beat spacing from the spectrum of the autocorrelation."""
    _, ratio = _snr(centered, fs, 8)
    smooth = centered
    if len(centered) >= 71 and (ratio is None or ratio <= 25):
        smooth = signal.savgol_filter(centered, 71, 2)
    spectrum = np.abs(np.fft.rfft(_autocorrelation(smooth), _NFFT))[:-1]
    for rank, index in enumerate(np.argsort(spectrum)[::-1][:6]):
        if index == 0:
            continue
        period = _NFFT / index
        distance = period - 20 if rank == 0 else 0.6 * period
        if int(fs / 5) <= distance <= int(fs / 0.5):
            return distance
    return None


def _valleys(samples, distance):
    """Suppress small excursions using the preceding pulse and amplitude distribution."""
    candidates, _ = signal.find_peaks(-samples, distance=distance)
    if len(candidates) < 2:
        return np.array([], dtype=int)
    heights = np.array([
        abs(samples[left:right].max())
        for left, right in zip(candidates, candidates[1:])
    ])
    threshold = np.percentile(heights, 0.7)
    keep = [candidates[0]]
    for i in range(1, len(heights)):
        strong = heights[i] >= 0.6 * heights[i - 1]
        if i == 1 and strong:
            keep.append(candidates[i])
        if strong or heights[i] >= threshold:
            keep.append(candidates[i + 1])
    return np.array(keep)


def _remove_baseline(samples, anchors):
    """Subtract cubic baselines over consecutive three-beat frames."""
    result = samples.copy()
    for i in range(0, len(anchors) - 1, 3):
        stop = min(i + 3, len(anchors) - 1)
        # Fit the last four anchors even when only one or two beats remain.
        knots = anchors[stop - 3:stop + 1]
        start, end = anchors[i], anchors[stop]
        baseline = interpolate.CubicSpline(knots, samples[knots])
        result[start:end] -= baseline(np.arange(start, end))
    result[anchors[-1]] = result[anchors[-1] - 1]
    return result


def _joined(values):
    return "|".join(map(str, values))


def _pressure_stats(out, name, values, indices=None):
    if indices is not None:
        out[f"{name}_idx"] = _joined(indices)
        out[f"{name}_values"] = _joined(values)
    out[f"{name}_nums"] = len(values)
    if len(values):
        out[f"{name}_empty_ratio"] = float(np.mean(~np.isfinite(values)))
        _segment_stats(out, name, values)


def _describe_waveform(out, prefix, samples, fs, high_hz):
    if not len(samples):
        return None
    valid = np.isfinite(samples)
    out[f"{prefix}_empty_ratio"] = float(np.mean(~valid))
    out[f"{prefix}_minus_ratio"] = float(np.mean(valid & (samples < 0)))
    _segment_stats(out, f"{prefix}_raw_amp", samples)
    if not valid.all():
        return None
    out[f"{prefix}_dc"] = float(samples.mean())
    if np.ptp(samples) == 0:
        return None
    out[f"{prefix}_snr"], out[f"{prefix}_snr_linear"] = _snr(samples, fs, high_hz)
    if len(samples) <= 27:  # filtfilt needs more than 3 * 9 padding samples.
        return None
    filtered = band_pass_filter(samples, fs=fs)
    _quality(out, prefix, samples, filtered, fs)
    if high_hz != 5:
        filtered = band_pass_filter(samples, a=high_hz, fs=fs)
    centered = filtered - filtered.mean()
    distance = _peak_distance(centered, fs)
    if distance is None:
        return filtered
    peaks = _valleys(-centered, distance)
    valleys = _valleys(centered, distance)
    if prefix == "ppg":
        for name, indices in (("peak", peaks), ("valley", valleys)):
            out[f"ppg_{name}_num"] = len(indices)
            if len(indices):
                out[f"ppg_{name}_idxs"] = _joined(indices)
        _segment_stats(out, "ppg_pulse_width", np.diff(valleys))
        if len(peaks) >= 4:
            _segment_stats(out, "ppg_filter_amp", _remove_baseline(-filtered, peaks))
    else:
        for name, indices in (("sbp", peaks), ("dbp", valleys)):
            if len(indices):
                _pressure_stats(out, name, samples[indices], indices)
    return filtered


def describe_segment(ppg, abp=None, fs=100, *, sbp=None, dbp=None, high_hz=5):
    """Describe one PPG segment and optional aligned ABP or separate BP readings.

    Samples are one-dimensional arrays. Indices are zero-based, pulse widths
    are in samples, and sequences of detected indices or values use "|".
    Undefined fields are None. For separate readings, counts include missing
    samples and statistics use only finite values.

    The original VitalDB job uses high_hz=8 for beat detection, filtered
    correlation and linear SNR. Other jobs use 5. Eq. 4 always uses 0.5–8 Hz.
    """
    if not np.isfinite(fs) or fs != int(fs) or fs <= 16 or high_hz not in (5, 8):
        raise ValueError("Use an integer sample rate above 16 Hz and high_hz of 5 or 8")
    if abp is not None and (sbp is not None or dbp is not None):
        raise ValueError("Supply either an ABP waveform or separate BP readings")
    ppg = _array(ppg)
    out = dict.fromkeys(FEATURE_TYPES)
    ppg_filtered = _describe_waveform(out, "ppg", ppg, int(fs), high_hz)
    if abp is not None:
        abp = _array(abp)
        if len(ppg) != len(abp):
            raise ValueError("PPG and ABP waveforms must be aligned")
        abp_filtered = _describe_waveform(out, "abp", abp, int(fs), high_hz)
        if ppg_filtered is not None and abp_filtered is not None:
            out["corr_ppg_abp_raw"] = float(np.corrcoef(ppg, abp)[0, 1])
            out["corr_ppg_abp_filter"] = float(np.corrcoef(ppg_filtered, abp_filtered)[0, 1])
    else:
        for name, values in (("sbp", sbp), ("dbp", dbp)):
            if values is not None:
                _pressure_stats(out, name, _array(values))
    return out
