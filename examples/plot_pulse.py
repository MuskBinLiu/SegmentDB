"""Plot one stored 100 Hz pulse and its fiducial points from pulse-features Parquet.

Use the first valid pulse in scan order. Only waveform and landmark columns
are read. The normalized PPG panel marks a directly detected notch, so a
fallback APG landmark cannot be mistaken for an observed PPG notch.
"""

import argparse
from pathlib import Path

import numpy as np


_WAVES = ("ppg_rep_pulse", "ppg_normalized", "vpg", "apg")
_MARKS = (
    {},
    {"O": "PPG_O", "S": "PPG_S", "N": "PPG_N_direct", "D": "PPG_D"},
    {name: "VPG_" + name for name in "wxyz"},
    {name: "APG_" + name for name in "abcdef"},
)


def read_pulse(path, dataset=None):
    """Scan bounded batches until a finite pulse with aligned traces is found."""
    import pyarrow.dataset as ds

    table = ds.dataset(path, format="parquet")
    columns = [*_WAVES, *(column for marks in _MARKS for column in marks.values())]
    if dataset is not None:
        columns.append("dataset")
    missing = set(columns) - set(table.schema.names)
    if missing:
        raise ValueError("Missing pulse-features columns: " + ", ".join(sorted(missing)))
    predicate = ds.field("dataset") == dataset if dataset is not None else None
    for batch in table.to_batches(columns=columns, filter=predicate, batch_size=32):
        for row in batch.to_pylist():
            if not all(row[name] for name in _WAVES):
                continue
            try:
                waves = [np.asarray(row[name].split("|"), dtype=float) for name in _WAVES]
            except ValueError:
                continue
            n = len(waves[0])
            if n < 2 or not all(len(y) == n and np.isfinite(y).all() for y in waves):
                continue
            if row["PPG_S"] is None or np.ptp(waves[1]) == 0:
                continue
            points = [
                {label: row[key] for label, key in marks.items() if row[key] is not None}
                for marks in _MARKS
            ]
            if all(0 <= i < n for group in points for i in group.values()):
                return waves, points
    raise ValueError("No valid representative pulse found in the selected data")


def _mark_points(ax, times, wave, points):
    """Spread nearby labels horizontally while keeping each dot on its sample."""
    ordered = sorted(points.items(), key=lambda pair: pair[1])
    position = 0.0
    gap = 0.05
    for i, (label, index) in enumerate(ordered):
        x = times[index]
        y = wave[index]
        target = 0.03 + 0.94 * x / times[-1]
        limit = 0.97 - gap * (len(ordered) - i - 1)
        position = min(max(target, position), limit)
        ax.plot(x, y, "o", ms=6, color="#a43916", mec="white", mew=0.8, zorder=3)
        ax.annotate(
            label, (x, y), xytext=(position, 0.94), textcoords="axes fraction",
            ha="center", va="center", color="#872e14", weight="bold",
            arrowprops={"arrowstyle": "-", "color": "#af765e", "lw": 0.8, "shrinkB": 4},
        )
        position += gap


def plot_pulse(waves, points, output):
    """Save the representative beat and aligned PPG, VPG and APG traces."""
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator

    fig = Figure(figsize=(8, 8.8), layout="constrained", facecolor="white")
    axes = fig.subplots(4, 1, sharex=True)
    times = np.arange(len(waves[0])) * 10  # milliseconds at 100 Hz
    panels = (
        ("A   Representative pulse", "Amplitude (a.u.)"),
        ("B   Min–max normalized PPG", "Amplitude"),
        ("C   VPG · Filtered first difference", "Per sample"),
        ("D   APG · Filtered second difference", "Per sample²"),
    )
    for i, (ax, wave, marks) in enumerate(zip(axes, waves, points)):
        title, unit = panels[i]
        ax.set_title(title, loc="left", fontsize=11, fontweight="bold", color="#17354c")
        missing = [label for label in _MARKS[i] if label not in marks]
        if missing:
            ax.set_title("Undetected  " + ", ".join(missing), loc="right",
                         fontsize=9, color="#505d6d")
        ax.set_ylabel(unit, fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["bottom", "left"]].set_color("#8394a4")
        ax.tick_params(labelsize=9, colors="#344a60")
        ax.yaxis.set_major_locator(MaxNLocator(5))
        ax.grid(axis="x", color="#e2e9ef")
        ax.set_axisbelow(True)
        if i >= 2:
            ax.axhline(0, color="#8394a4", ls="--", lw=0.8)
        ax.plot(times, wave, lw=1.8, color="#155e85")
        span = np.ptp(wave) or 1
        ax.set_ylim(wave.min() - 0.08 * span, wave.max() + (0.32 if marks else 0.08) * span)
        _mark_points(ax, times, wave, marks)
    axes[-1].set_xlabel("Time from pulse onset (ms)")
    axes[-1].set_xlim(-0.03 * times[-1], 1.03 * times[-1])
    fig.align_ylabels(axes)
    fig.savefig(output, dpi=300)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Pulse-features Parquet file or directory")
    parser.add_argument("output", type=Path, help="PNG, SVG or PDF figure")
    parser.add_argument("--dataset", help="Restrict a mixed table to one dataset")
    args = parser.parse_args(argv)
    if args.output.suffix.lower() not in (".png", ".svg", ".pdf"):
        parser.error("Use a .png, .svg or .pdf output path")
    try:
        waves, points = read_pulse(args.input, args.dataset)
    except ValueError as error:
        parser.error(str(error))
    plot_pulse(waves, points, args.output)


if __name__ == "__main__":
    main()
