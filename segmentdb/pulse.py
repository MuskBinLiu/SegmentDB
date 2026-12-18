"""Representative PPG pulses and source implementations of Table 7 features."""

import random
from typing import NamedTuple

import numpy as np
from scipy import interpolate, signal, stats

from .features import band_pass_filter


PULSE_TYPES = {
    f"pulse_{name}": float
    for name in (
        "os_area", "on_area", "sd_area", "so2_area", "do2_area",
        "on_no2_area", "sd_do2_area", "an", "ai", "mnpv", "f1", "a1",
        "std", "mad", "skew", "hx", "sarea_k", "darea_k",
        "st", "dt", "pw", "pw75", "pw25", "sw25", "dw50",
        "so2_os_ratio", "peak_mean_gap", "pearson_kurtosis",
        "normalized_amplitude_entropy", "k_index_ratio", "peak_gap",
    )
}


def _moving_average(values, width):
    # The original eventMAPD detector uses cumulative sums during warm-up.
    sums = np.cumsum(values, dtype=float)
    sums[width:] -= sums[:-width]
    sums[width - 1:] /= width
    return sums


def _valleys(filtered, fs):
    """Apply eventMAPD to the inverted, band-pass filtered signal."""
    inverted = -filtered
    power = np.maximum(inverted, 0) ** 2
    peak_width = round(0.111 * fs)
    peak = _moving_average(power, peak_width)
    beat = _moving_average(power, round(0.667 * fs))
    waves = peak > beat + 0.02 * power.mean()
    starts = np.flatnonzero(~waves[:-1] & waves[1:])
    ends = np.flatnonzero(waves[:-1] & ~waves[1:])
    if not starts.size:
        return []

    valleys = []
    previous = 0
    for start, end in zip(starts, ends[ends > starts[0]]):
        if end - start < peak_width:
            continue
        peaks, info = signal.find_peaks(inverted[start:end], prominence=(None, None))
        if peaks.size:
            index = start + peaks[np.argmax(info["prominences"])]
            if index - previous > round(0.3 * fs):
                valleys.append(index)
                previous = index
    return valleys


def _shape_factor(values):
    span = np.ptp(values)
    return (values.mean() - values.min()) / span if span else None


def pulse_features(pulse, fs=100):
    """Describe one filtered pulse, from a valley up to the next valley.

    Widths and times count samples. Areas sum min-max normalized amplitudes.
    F1 is the first non-DC Fourier frequency in Hz and A1 its amplitude.
    Features requiring an unobserved notch or diastolic peak remain null.

    Six names describe the original implementation where it differs from
    Table 7. Here S is the systolic peak index, D the diastolic peak index
    and x the min-max normalized pulse.

    * so2_os_ratio (RI) divides SO2 area by OS area.
    * peak_mean_gap (AO_Mean) is the absolute gap between x[S] and mean(x).
    * pearson_kurtosis (Kurt) uses Pearson kurtosis, with normal value 3.
    * normalized_amplitude_entropy (SEN) divides Hx by log2 of the number
      of distinct amplitudes rounded to two decimals.
    * k_index_ratio (K) uses (mean(x) - x[0]) / (S - x[0]), with index S.
    * peak_gap (DeltaT) counts samples between S and D.
    """
    out = dict.fromkeys(PULSE_TYPES)
    x = np.asarray(pulse, dtype=float)
    if x.ndim != 1 or x.size < 4 or not np.all(np.isfinite(x)) or np.ptp(x) == 0:
        return out
    x = (x - x.min()) / np.ptp(x)
    s = int(np.argmax(x))
    if s == 0 or s == x.size - 1:
        return out

    # O = onset, S = systolic peak, N = notch, D = diastolic peak, O2 = end.
    up, down = x[:s], x[s:]
    mean = x.mean()
    _, counts = np.unique(np.round(x, 2), return_counts=True)
    entropy = stats.entropy(counts, base=2)
    os_area, so2_area = np.round([up.sum(), down.sum()], 4)
    out.update(
        pulse_os_area=os_area,
        pulse_so2_area=so2_area,
        pulse_so2_os_ratio=so2_area / os_area if os_area else None,
        pulse_mnpv=1 / (1 + mean),
        pulse_peak_mean_gap=abs(x[s] - mean),
        pulse_f1=fs / x.size,
        pulse_a1=2 * abs(np.fft.rfft(x - mean)[1]) / x.size,
        pulse_std=x.std(ddof=1),
        pulse_mad=np.abs(x - np.round(mean, 4)).mean(),
        pulse_pearson_kurtosis=stats.kurtosis(x, fisher=False),
        pulse_skew=stats.skew(x, bias=False),
        pulse_hx=entropy,
        pulse_normalized_amplitude_entropy=np.round(entropy, 4) / np.log2(counts.size),
        pulse_k_index_ratio=(np.round(mean, 4) - x[0]) / (s - x[0]) if s != x[0] else None,
        pulse_sarea_k=_shape_factor(up),
        pulse_darea_k=_shape_factor(down),
        pulse_st=s,
        pulse_dt=down.size,
        pulse_pw=x.size,
        pulse_pw75=np.count_nonzero(x >= 0.75),
        pulse_pw25=np.count_nonzero(x >= 0.25),
        pulse_sw25=np.count_nonzero(up >= 0.25),
        pulse_dw50=np.count_nonzero(down >= 0.5),
    )

    # At 100 Hz the original detector requires >10 samples after S and
    # at least five samples from D to the end of the pulse.
    peaks, _ = signal.find_peaks(down)
    candidates = peaks[(peaks > 0.10 * fs) & (down.size - peaks >= 0.05 * fs)]
    if candidates.size:
        d = s + candidates[0]
        out["pulse_ai"] = x[d]
        out["pulse_peak_gap"] = d - s
        sd_area, do2_area = np.round([x[s:d].sum(), x[d:].sum()], 4)
        out["pulse_sd_area"] = sd_area
        out["pulse_do2_area"] = do2_area
        out["pulse_sd_do2_area"] = sd_area / do2_area if do2_area else None
        notches, _ = signal.find_peaks(-x[s:d + 1])
        if notches.size:
            n = s + notches[np.argmin(x[s + notches])]
            out["pulse_an"] = x[n]
            on_area, no2_area = np.round([x[:n].sum(), x[n:].sum()], 4)
            out["pulse_on_area"] = on_area
            out["pulse_on_no2_area"] = on_area / no2_area if no2_area else None

    return {
        k: round(float(v), 4) if v is not None and np.isfinite(v) else None
        for k, v in out.items()
    }


class PulseSelection(NamedTuple):
    """A beat with its start and the valley indices on the 100 Hz time grid."""

    filtered: np.ndarray
    valleys: np.ndarray
    start: int | None
    pulse: np.ndarray | None


def _short_pulse(x, fs, rng):
    """Select a complete beat from a resampled PPG-BP clip.

    The five-sample average preserves the source's edge samples. SciPy
    local minima with 15-sample spacing replace the third-party lookahead
    detector. The cubic spline through the valleys reduces to a line with
    two knots and a parabola with three.
    """
    smoothed = x.copy()
    smoothed[3:-2] = np.convolve(x, np.ones(5) / 5, mode="valid")[1:]
    valleys, _ = signal.find_peaks(-smoothed, distance=round(0.15 * fs))
    widths = np.diff(valleys)
    candidates = np.flatnonzero((widths > 0.3 * fs) & (widths < 2.5 * fs))
    if not 1 <= candidates.size <= 2:
        return PulseSelection(smoothed, valleys, None, None)
    i = rng.choice(candidates)
    start, end = valleys[i:i + 2]
    baseline = interpolate.CubicSpline(valleys, smoothed[valleys])
    pulse = smoothed[start:end] - baseline(np.arange(start, end))
    if pulse.min() < 0 or np.ptp(pulse) == 0:
        return PulseSelection(smoothed, valleys, None, None)
    return PulseSelection(smoothed, valleys, int(start), pulse)


def select_pulse(ppg, fs=100, *, seed=0, short_clip=False):
    """Select one complete pulse and retain its position in the processed signal.

    A local seed makes random selection repeatable across Spark task retries.
    Pass a different seed to resample the representative pulse.
    Set short_clip=True for a 2.1-second PPG-BP clip already at 100 Hz.
    """
    x = np.asarray(ppg, dtype=float)
    if x.ndim != 1 or x.size < 28 or not np.all(np.isfinite(x)) or x.std() == 0:
        return PulseSelection(x, np.array([], dtype=int), None, None)
    rng = random.Random(seed)
    if short_clip:
        return _short_pulse(x, fs, rng)
    filtered = band_pass_filter((x - x.mean()) / x.std(), order=4, b=0.5, a=8, fs=fs)
    valleys = np.asarray(_valleys(filtered, fs), dtype=int)
    if len(valleys) < 2:
        return PulseSelection(filtered, valleys, None, None)
    # Skip the first interval where possible, as in the random pulse extractor.
    i = rng.randrange(1, len(valleys) - 1) if len(valleys) > 2 else 0
    start, end = valleys[i:i + 2]
    return PulseSelection(filtered, valleys, int(start), filtered[start:end])


def describe_pulse(ppg, fs=100, *, seed=0, short_clip=False):
    """Select one representative beat and compute its Table 7 descriptors."""
    selected = select_pulse(ppg, fs, seed=seed, short_clip=short_clip)
    return pulse_features(selected.pulse, fs)
