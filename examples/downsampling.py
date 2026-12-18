"""Compare 1,000 Hz and 100 Hz PPG-BP timing features as in SegmentDB Fig. 12.

Run `python examples/downsampling.py CLIPS --csv agreement.csv --plot figure12.png`.
CLIPS is a directory of PPG-BP .txt files or a single file. Each file holds
one 2.1 s clip of whitespace-separated samples at 1,000 Hz. The calculation
uses NumPy and SciPy. Matplotlib is optional and only used for --plot.

`analyze(clips)` accepts an iterable of sample arrays. It returns clip counts
and an (n, 2) array for each feature, in milliseconds, with the original
measurement in the first column. `agreement(pairs)` returns the RMSE, bias
and limits of agreement for one such array.

Adapted from ppg2bp_downsample_analysis_v4.py. This experiment filters once
before decimation, independently of the database's FFT resampling pipeline.
"""

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy import signal


LABELS = {
    "peak": "Peak position",
    "valley": "Valley position",
    "width": "Pulse width",
    "max_slope": "Time of maximum upstroke slope",
}


def _normalize(samples):
    span = np.ptp(samples)
    return (samples - samples.min()) / span if span else np.zeros_like(samples)


def _features(x, fs):
    """Measure normalized pulse landmarks away from the outer 5% of a clip."""
    def detect(y):
        idx, _ = signal.find_peaks(y, height=0.6, distance=int(fs * 0.3))
        return idx[(idx > 0.05 * len(x)) & (idx < 0.95 * len(x))]

    peaks, valleys = detect(x), detect(1 - x)
    widths = signal.peak_widths(x, peaks, rel_height=0.5)[0]
    upstrokes = []
    for peak in peaks:
        prior = valleys[valleys < peak]
        if len(prior) and prior[-1] < peak - 1:
            start = prior[-1]
            upstrokes.append(start + np.argmax(np.diff(x[start:peak + 1])))
    ms = 1000.0 / fs
    return {
        "peak": peaks * ms,
        "valley": valleys * ms,
        "width": widths * ms,
        "max_slope": np.asarray(upstrokes) * ms,
    }


def analyze(clips):
    """Pair landmarks in chronological order within each clip, then pool them."""
    coefficients = signal.butter(4, (0.5, 8), btype="bandpass", fs=1000)
    padlen = 3 * max(map(len, coefficients))
    counts = dict(clips=0, unusable=0, mismatched=0, slope_mismatches=0)
    pairs = {name: [] for name in LABELS}
    for clip in clips:
        counts["clips"] += 1
        raw = np.asarray(clip, dtype=float)
        if raw.ndim != 1:
            raise ValueError("Expected a single PPG channel per clip")
        # The original text loader drops non-finite values and the -9999 marker.
        raw = raw[np.isfinite(raw) & (raw != -9999)]
        if raw.size <= padlen or np.ptp(raw) == 0:
            counts["unusable"] += 1
            continue
        filtered = _normalize(signal.filtfilt(*coefficients, raw, padlen=padlen))
        before = _features(filtered, 1000)
        after = _features(_normalize(filtered[::10]), 100)
        if any(len(before[k]) != len(after[k]) for k in ("peak", "valley", "width")):
            counts["mismatched"] += 1
            continue
        for name in LABELS:
            # A different number of preceding valleys can make slope counts
            # disagree even when peak counts agree. Never pair across clips.
            if len(before[name]) != len(after[name]):
                counts["slope_mismatches"] += 1
                continue
            pairs[name].extend(zip(before[name], after[name]))
    return counts, {k: np.asarray(v, dtype=float).reshape(-1, 2) for k, v in pairs.items()}


def agreement(pairs):
    """Bland–Altman differences use 1,000 Hz minus 100 Hz, in milliseconds."""
    n = len(pairs)
    result = dict(n=n, rmse_ms=None, bias_ms=None, lower_loa_ms=None, upper_loa_ms=None)
    if n:
        diff = pairs[:, 0] - pairs[:, 1]
        bias = float(diff.mean())
        result.update(rmse_ms=float(np.sqrt(np.mean(diff ** 2))), bias_ms=bias)
        if n >= 2:
            margin = 1.96 * float(diff.std(ddof=1))
            result.update(lower_loa_ms=bias - margin, upper_loa_ms=bias + margin)
    return result


def plot_agreement(pairs, path):
    """Save the four panels in paper order, without opening a GUI."""
    from matplotlib.figure import Figure

    fig = Figure(figsize=(11, 8), layout="constrained")
    axes = fig.subplots(2, 2)
    for letter, name, ax in zip("ABCD", LABELS, axes.flat):
        data = pairs[name]
        stats = agreement(data)
        ax.set_title(f"{letter}   {LABELS[name]}", loc="left", fontweight="bold")
        ax.set_xlabel("Mean of paired measurements (ms)")
        ax.set_ylabel("1,000 Hz − 100 Hz (ms)")
        ax.grid(alpha=0.2)
        ax.set_axisbelow(True)
        if not len(data):
            ax.text(0.5, 0.5, "No matched measurements", transform=ax.transAxes, ha="center")
            continue
        ax.scatter(data.mean(axis=1), data[:, 0] - data[:, 1],
                   marker="D", s=10, alpha=0.45, color="#246aaa", edgecolors="none")
        ax.axhline(0, color="#334155", ls=":", lw=1)
        ax.axhline(stats["bias_ms"], color="#b63832", label=f"Bias {stats['bias_ms']:.2f} ms")
        for key, label in (("upper_loa_ms", "Upper limit"), ("lower_loa_ms", "Lower limit")):
            if stats[key] is not None:
                ax.axhline(stats[key], color="#b63832", ls="--", lw=1,
                           label=f"{label} {stats[key]:.2f} ms")
        ax.legend(fontsize=8, loc="best")
    fig.savefig(path, dpi=200)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Measure PPG-BP downsampling agreement (Fig. 12)")
    parser.add_argument("clips", type=Path, help="PPG-BP text file or folder of text clips")
    parser.add_argument("--plot", type=Path, help="Write a four-panel Bland–Altman figure")
    parser.add_argument("--csv", type=Path, help="Write one summary row per timing feature")
    args = parser.parse_args(argv)
    files = sorted(args.clips.glob("*.txt")) if args.clips.is_dir() else [args.clips]
    if not files or not all(path.is_file() for path in files):
        parser.error("No PPG-BP text clips found")
    clips = (path.read_text(encoding="utf-8-sig").split() for path in files)
    counts, pairs = analyze(clips)
    print("  ".join(f"{name}={value}" for name, value in counts.items()))
    rows = [dict(feature=name, **agreement(data)) for name, data in pairs.items()]
    for row in rows:
        rmse = row["rmse_ms"]
        display = f"{rmse:.2f} ms" if rmse is not None else "unavailable"
        print(f"{LABELS[row['feature']]}   n={row['n']}   RMSE {display}")
    if args.csv:
        with args.csv.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
    if args.plot:
        plot_agreement(pairs, args.plot)


if __name__ == "__main__":
    main()
