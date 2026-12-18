"""Replay historical PPG-BP pulse extraction on the original 2.1-second clips."""

import numpy as np
from scipy import interpolate, signal
from scipy.stats import entropy

from .modeling import PULSE_COLUMNS
from .pwa import describe_pwa


def _valleys(x, lookahead=15):
    """Confirm alternating extrema using the next 15 samples at 100 Hz."""
    high, low = -np.inf, np.inf
    first = True
    valleys = []
    for t, value in enumerate(x[:-lookahead]):
        if value > high:
            high = value
        if value < low:
            low, valley = value, t
        ahead = x[t:t + lookahead]
        if high < np.inf and value < high and ahead.max() < high:
            # After a confirmed peak, search only for a valley.
            high = low = np.inf
        elif low > -np.inf and value > low and ahead.min() > low:
            # The detector discards its first extremum at the left edge.
            if not first:
                valleys.append(valley)
            high = low = -np.inf
        else:
            continue
        first = False
    return np.asarray(valleys, dtype=int)


def _prepare_clip(samples):
    """Return the smoothed clip, spline knots and eligible gap indices."""
    samples = np.asarray(samples, dtype=float)
    if samples.shape != (2100,) or not np.isfinite(samples).all():
        raise ValueError("Expected a finite 2,100-sample PPG-BP clip")
    x = signal.resample(samples, 210)
    # Preserve exactly three samples at the left edge and two at the right.
    x[3:-2] = np.lib.stride_tricks.sliding_window_view(x, 5)[1:].mean(axis=1)
    valleys = _valleys(x)
    widths = np.diff(valleys)
    eligible = np.flatnonzero((widths > 30) & (widths < 250))
    return x, np.r_[0, valleys, len(x) - 1], eligible


def _selected_beat(x, knots, eligible, pulse_idx):
    """Apply the original choice to a prepared clip and check the pulse quality."""
    if not (1 <= len(eligible) <= 2 and pulse_idx in range(len(eligible))):
        raise ValueError("The saved pulse choice does not fit the detected valleys")
    # The historical script found gaps between interior valleys, then applied
    # those same indices to the sequence padded with endpoints. Keep the offset
    # to recover the actual beat selected in the study.
    gap = eligible[int(pulse_idx)]
    start, stop = knots[gap:gap + 2]
    baseline = interpolate.interp1d(knots, x[knots], kind="cubic")
    beat = x[start:stop] - baseline(np.arange(start, stop))
    span = np.ptp(beat)
    # Subtraction at a spline knot can leave a tiny negative residual. Do not
    # reject a historical pulse because the interpolation library changed.
    tol = 128 * np.spacing(np.abs(x).max())
    if (len(beat) < 30 or beat.min() < -tol or not span
            or np.argmax(beat) in (0, len(beat) - 1)):
        return None
    return (beat - beat.min()) / span


def replay_windows(clips, stop_clip, second_choice=False):
    """Yield one-based clip numbers and their selected pulses, including missing rows.

    The stop clip is the last saved window for the subject. The archive
    only distinguishes the two possible beats when both gaps are eligible.
    """
    if stop_clip not in (1, 2, 3) or len(clips) < stop_clip:
        raise ValueError("Expected a final clip number from 1 to 3")
    for number in range(1, stop_clip + 1):
        raw = np.asarray(clips[number - 1], dtype=float)
        # The source archive contains two double-length recordings. Neither
        # was saved as an observation in the original 2.1-second cohort.
        if len(raw) == 4200 and number < stop_clip:
            continue
        x, knots, eligible = _prepare_clip(raw)
        if len(knots) < 4:
            # A failed cubic fit caused the legacy exception handler to retain
            # an empty row and continue to the next clip.
            yield number, None
            continue
        if number < stop_clip:
            continue
        if len(eligible) not in (1, 2):
            yield number, None
            continue
        # A zero default replays the missing result on rejected final clips.
        # No random state or timing offsets are needed for this step.
        yield number, _selected_beat(x, knots, eligible, int(second_choice))


def feature_batches(pulse):
    """Return the earlier and later 30-column input dictionaries in that order.

    A missing beat corresponds to an observed window with no pulse features.
    Keep both rows so the saved split and its multiplicities are unchanged.
    """
    columns = PULSE_COLUMNS[6:]
    if pulse is None:
        return dict.fromkeys(columns), dict.fromkeys(columns)

    values = describe_pwa(pulse)
    if values["HR"] is None:
        raise ValueError("Expected a valid representative pulse or None")
    later = {name: values[name] for name in columns}
    x = np.asarray(pulse, dtype=float)
    x = (x - x.min()) / np.ptp(x)

    # The archived K uses NumPy rounding at both steps. Python's scalar
    # round can give a different result at the fourth-decimal boundary.
    s = int(np.argmax(x))
    k = (np.round(x.mean(), 4) - x[0]) / (s - x[0])
    later["K"] = float(np.round(k, 4))

    # Reproduce the earlier batch by counting distinct amplitudes at
    # full precision. describe_pwa bins them to two decimals for the later
    # batch. Both normalize the rounded entropy by log2 of the bin count.
    _, counts = np.unique(x, return_counts=True)
    hx = float(np.round(entropy(counts, base=2), 4))
    earlier = dict(later, Hx=hx, SEN=float(np.round(hx / np.log2(counts.size), 4)))
    return earlier, later
