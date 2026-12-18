"""Read the two public recordings used in the README, entirely in memory.

MIMIC-III Waveform Database v1.0, Moody et al. (2020), ODbL 1.0
https://physionet.org/content/mimic3wdb/1.0/39/3981728/
VitalDB Open Dataset, Lee et al. (2022), CC BY 4.0
https://vitaldb.net/dataset/

See the README for time offsets, processing and license links.
"""

import argparse
import gzip
import hashlib
from io import BytesIO
from urllib.request import urlopen

import numpy as np
from scipy.signal import resample_poly

from segmentdb.preprocessing import process_window


def _download(url):
    with urlopen(url, timeout=60) as response:
        data = response.read()
    return gzip.decompress(data) if data.startswith(b"\x1f\x8b") else data


def load_mimic():
    """Read seconds [20, 50) of segment 3981728_0018 at 125 Hz."""
    data = _download("https://physionet.org/files/mimic3wdb/1.0/39/3981728/3981728_0018.dat")
    # This decoder is specific to the channel order and gains in the matching .hea.
    expected = "085fd709a378957f71391a9f2c40621d97a6306a557c1a0b4f74a78cea3595b9"
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError("MIMIC file changed. Check the WFDB header before decoding.")
    samples = np.frombuffer(data, dtype="<i2").reshape(-1, 6)[20 * 125:50 * 125, 4:6]
    if np.any(samples == -32768):
        raise ValueError("Missing samples in the MIMIC window")
    pleth, abp = samples.astype(float).T
    return pleth / 1023, (abp - 307) / 17.0611


def load_vitaldb():
    """Read seconds [3210, 3240) of case 1 and convert both tracks to 100 Hz."""
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    tracks = pq.read_table(
        BytesIO(_download("https://api.vitaldb.net/1.parquet")),
        columns=["dt", "tname", "srate", "ivals", "gain", "bias"],
        filters=[("dname", "=", "SNUADC"), ("tname", "in", ["PLETH", "ART"])],
    )
    start = pc.min(tracks["dt"]).as_py()
    output = []
    for channel in ("PLETH", "ART"):
        # Keep two seconds on each side during anti-alias filtering.
        rows = tracks.filter(pc.equal(tracks["tname"], channel)).sort_by("dt")
        blocks = rows.slice(3208, 34).to_pylist()
        times = np.array([block["dt"] for block in blocks])
        if not np.array_equal(times - start, np.arange(3208, 3242)):
            raise ValueError(f"Missing or misaligned {channel} blocks")
        if any(b["srate"] != 500 or len(b["ivals"]) != 500 for b in blocks):
            raise ValueError(f"Unexpected {channel} sampling rate or block size")
        waveform = np.concatenate([
            np.asarray(b["ivals"], dtype=float) * b["gain"] + b["bias"] for b in blocks
        ])
        if not np.isfinite(waveform).all():
            raise ValueError(f"Missing samples in {channel}")
        output.append(resample_poly(waveform, 1, 5)[200:-200])
    return tuple(output)


def plot_excerpts(rows):
    """Show the same four seconds as the overview with calibrated pressure axes."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(10, 4.8), sharex=True, layout="constrained")
    axes[1, 1].sharey(axes[1, 0])
    time = np.arange(1500, 1900) / 100
    for col, (name, color) in enumerate([("MIMIC-III", "#1465c0"), ("VitalDB", "#007c74")]):
        axes[0, col].set_title(name, color=color, weight="bold")
        for i, field in enumerate(("ppg", "abp")):
            ax = axes[i, col]
            samples = np.fromstring(rows[col][field], sep="|")[1500:1900]
            ax.plot(time, samples, color=color, linewidth=1.6)
            ax.set_xticks(range(15, 20))
            ax.set_xlim(15, 19)
            ax.grid(alpha=0.2)
            ax.spines[["top", "right"]].set_visible(False)
        axes[1, col].set_xlabel("Time within window (s)")
    axes[0, 0].set_ylabel("PPG (a.u.)")
    axes[1, 0].set_ylabel("ABP (mmHg)")
    fig.supxlabel("MIMIC-III Waveform Database v1.0 · Moody et al. (ODbL 1.0)"
                  "      |      VitalDB · Lee et al. (CC BY 4.0)", fontsize=9)
    plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot", action="store_true", help="Show the README excerpts with Matplotlib")
    args = parser.parse_args()
    rows = []
    for dataset, load in (("mimic-iii", load_mimic), ("vitaldb", load_vitaldb)):
        row = process_window(dataset, *load())
        rows.append(row)
        print(f"{dataset}  SBP {row['sbp_median']:.1f}  DBP {row['dbp_median']:.1f} mmHg")
    if args.plot:
        plot_excerpts(rows)
