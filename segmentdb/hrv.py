"""PPG valley interval features from Table 5 of the SegmentDB paper."""

import warnings

import numpy as np


# Preserve the column order and spelling of the original Spark HRV schema.
HRV_TYPES = {
    f"ppg_{name}": float
    for name in (
        "mean_nni", "sdnn", "sdsd", "rmssd", "median_nni", "nni_50",
        "pnni_50", "nni_20", "pnni_20", "range_nni", "cvsd", "cvnni",
        "mean_hr", "max_hr", "min_hr", "std_hr",
        "total_power", "vlf", "lf", "hf", "lf_hf_ratio", "lfnu", "hfnu",
        "triangular_index", "tinn", "sd1", "sd2", "ratio_sd2_sd1",
        "csi", "cvi", "Modified_csi", "sampen",
    )
}


def describe_hrv(valleys, fs=100):
    """Compute HRV descriptors from increasing PPG valley indices in samples.

    Intervals are in milliseconds. At least two plausible intervals are
    required. Undefined results, including TINN in hrv-analysis 1.0.5,
    are returned as None.
    """
    if not np.isfinite(fs) or fs <= 0:
        raise ValueError("The sampling rate must be positive and finite")
    out = dict.fromkeys(HRV_TYPES)
    indices = np.asarray(valleys, dtype=float)
    if indices.ndim != 1 or indices.size < 3 or not np.isfinite(indices).all():
        return out
    rr = np.diff(indices) * (1000.0 / fs)
    if indices[0] < 0 or (rr <= 0).any() or np.count_nonzero((rr >= 300) & (rr <= 2000)) < 2:
        return out

    try:
        import hrvanalysis as hrv
    except ImportError as exc:
        raise ImportError("Install the SegmentDB [hrv] extra to compute HRV features") from exc

    # Linear interpolation before and after Malik ectopic beat removal.
    nn = hrv.get_nn_intervals(
        rr.tolist(), low_rri=300, high_rri=2000, interpolation_method="linear",
        ectopic_beats_removal_method="malik", verbose=False,
    )
    extractors = [
        hrv.get_time_domain_features,
        hrv.get_frequency_domain_features,
        hrv.get_geometrical_features,
    ]
    if len(nn) >= 3:
        extractors.extend([hrv.get_poincare_plot_features, hrv.get_csi_cvi_features, hrv.get_sampen])

    # A 30 s window shortens Welch's default segment. Constant intervals
    # can leave ratios and sample entropy undefined.
    with warnings.catch_warnings(), np.errstate(divide="ignore", invalid="ignore"):
        warnings.filterwarnings("ignore", "nperseg.*greater than input length", UserWarning)
        warnings.filterwarnings("ignore", "Zero vectors are within tolerance", RuntimeWarning)
        for extract in extractors:
            for name, value in extract(nn).items():
                key = f"ppg_{name}"
                if key in out and value is not None and np.isfinite(value):
                    out[key] = float(value)
    return out
