"""Two-stage Spark pulse wave analysis for the six SegmentDB datasets.

The representative pulse is a materialized intermediate, so the feature
job can be rerun without reselecting a beat. Both jobs stream partitions.
The 164 numeric column names and their order follow the extraction jobs.
They include the Table 7 candidates and the wider set used for analysis.
"""

from functools import partial

import numpy as np
from scipy import signal

from .features import FEATURE_TYPES, band_pass_filter, describe_segment
from .preprocessing import SOURCES
from .pulse import pulse_features, select_pulse


_WIDTHS = (0.1, 0.25, 0.33, 0.5, 0.66, 0.75)
_LANDMARKS = (
    "PPG_O", "PPG_S", "PPG_N", "PPG_D",
    "VPG_w", "VPG_x", "VPG_y", "VPG_z",
    "APG_a", "APG_b", "APG_c", "APG_d", "APG_e", "APG_f",
)
_EXTRA = {
    "ppg_normalized": "string", "vpg": "string", "apg": "string",
    **dict.fromkeys(_LANDMARKS, "long"),
    "PPG_N_direct": "long", "VPG_wy_area_corrected": "double",
    "A1_A2_corrected": "double", "A1_A3_corrected": "double",
}


def _width_columns(fraction):
    tag = "p" + str(fraction).replace(".", "")
    return (
        f"HR_{tag}", f"S_{tag}", f"D_{tag}", f"S_{tag}_D_{tag}",
        f"S_{tag}_S", f"S_{tag}_D", f"S_{tag}_N", f"S_{tag}_DeltaT", f"S_{tag}_HR",
    )


PWA_FEATURES = (
    "OS_area", "ON_area", "Ow_area", "wS_area", "SD_area", "SO2_area",
    "NO2_area", "DO2_area", "RI", "ON_NO2_area", "SD_DO2_area",
    "AO", "ASys", "AN", "ADia", "Aw", "Ax", "Ay", "Az", "Aa", "Ab", "Ac", "Ad", "Ae",
    "AI", "Ac_AS", "AN_AS", "AD_AS_AS", "AS_S", "AS_D", "AN_N", "AS_HR_S",
    "AN_HR_N", "mNPV", "AO_Mean",
    "VPG_AO", "VPG_AS", "VPG_AN", "VPG_ADia", "VPG_AO2", "VPG_Aw", "VPG_Ax",
    "VPG_Ay", "VPG_Az", "VPG_Aa", "VPG_Ab", "VPG_Ac", "VPG_Ad", "VPG_Ae",
    "VPG_Ac_Aw", "VPG_Ab_Aa", "VPG_Ow_area", "VPG_wy_area", "VPG_Sc_OO2_area",
    "VPG_Ow_wy_area", "VPG_OS_mean", "VPG_SO2_mean",
    "APG_Aa", "APG_Ab", "APG_Ac", "APG_Ad", "APG_Ae", "APG_Ab_Aa", "APG_Ac_Aa",
    "APG_Ad_Aa", "APG_Ae_Aa", "APG_index", "APG_Ab_Ac_Ad_Aa", "APG_Oa_area",
    "APG_ab_area", "APG_Oa_ab_area", "APG_AaMean", "APG_AbMean", "APG_OS_mean",
    "APG_SO2_mean",
    "F1", "A1", "P1", "R1", "I1", "F1_F2", "F1_F3", "A1_A2", "A1_A3",
    "FFT0_2_area", "FFT2_5_area", "FFT0_2_FFT2_5_area",
    "Mean", "Median", "STD", "MAD", "Q1", "Q3", "IQR", "Kurt", "Skew", "Hx", "SEN",
    "K", "SAreaK", "DAreaK",
    *(name for fraction in _WIDTHS for name in _width_columns(fraction)),
    "DT", "DeltaT", "HR", "Sc", "Sd", "S_HR", "N_HR", "D_HR", "DeltaT_HR",
)


def _encode(values):
    return "|".join(map(str, values)) if values is not None and len(values) else None


def _pulse_fields(dataset):
    from .segmentation import channel_names

    fields = {
        "ppg_rep_pulse": str,
        "ppg_similiar_pulse_idxs": str,  # Preserve the original column spelling.
        "ppg_pulse_valley_idxs": str,
        "ppg_rep_pulse_idx": int,
        "ppg_snr": float, "ppg_snr_linear": float, "ppg_ypeak": float,
    }
    if dataset == "ppg-bp":
        fields.update(ppg_raw_pulse=str, ppg_filter_pulse=str)
    has_abp = "abp" in channel_names(dataset)
    for name, dtype in FEATURE_TYPES.items():
        if name.startswith(("sbp_", "dbp_", "abp_")):
            if not has_abp and name.startswith("abp_"):
                continue
            if not has_abp and name.endswith(("_idx", "_values")):
                continue
            fields[name] = dtype
    return fields


def _representatives(records, *, dataset, fields):
    from .segmentation import channel_names

    short = dataset == "ppg-bp"
    for record in records:
        channels = {}
        for name in channel_names(dataset):
            values = np.asarray(record[name].split("|"), dtype=float)
            if len(values) != record[f"{name}_length"]:
                raise ValueError(f"Stored {name} sample count does not match its length")
            channels[name] = values
        ppg = channels.pop("ppg")
        if dataset == "ring-bp-dynamic":
            ppg = ppg[::-1]
        selection = select_pulse(
            ppg, short_clip=short, seed=f"{dataset}|{record.subject_seg_id}|{record.window_id}",
        )
        # The PWA job measures quality on the processed PPG and uses an
        # 8 Hz upper cutoff for ABP peak detection on all three ABP sources.
        values = describe_segment(selection.filtered, high_hz=8, **channels)
        pulse = selection.pulse
        if short and pulse is not None:
            start = selection.start
            values["ppg_raw_pulse"] = _encode(ppg[start:start + len(pulse)])
            values["ppg_filter_pulse"] = _encode(pulse)
            pulse = (pulse - pulse.min()) / np.ptp(pulse)
        valleys = _encode(selection.valleys)
        values.update(
            ppg_rep_pulse=_encode(pulse), ppg_rep_pulse_idx=selection.start,
            ppg_pulse_valley_idxs=valleys, ppg_similiar_pulse_idxs=valleys,
        )
        yield tuple(record) + tuple(values[name] for name in fields)


def _windows(frame, dataset, partitions):
    from pyspark.sql import functions as F

    if dataset not in SOURCES:
        raise ValueError(f"Unknown dataset {dataset!r}")
    windows = frame.where(F.col("dataset") == dataset)
    if partitions is not None:
        if type(partitions) is not int or partitions < 1:
            raise ValueError("partitions must be a positive integer")
        windows = windows.repartition(partitions, "subject_seg_id", "window_id")
    return windows


def extract_pulses(segments, dataset, *, partitions=None):
    """Extract one representative pulse per stored 100 Hz window.

    The original random-selection mode stores all candidate valley indices
    in both index strings. The chosen start is a zero-based sample offset.
    Ring-BP-Dynamic offsets refer to the reversed PPG, as in its PWA job.
    PPG-BP raw pulse slices refer to the resampled 100 Hz input. Its
    representative pulse has already been normalized after baseline removal.
    BP medians are recalculated on these channels. The processed PPG SNR
    uses dB, and ppg_snr_linear retains the Spark job's original ratio.
    Failed selection leaves the window in this table with a null pulse.
    """
    from .segmentation import segment_schema

    windows = _windows(segments, dataset, partitions)
    schema = segment_schema(dataset)
    windows = windows.select(*schema.names)
    fields = _pulse_fields(dataset)
    types = {str: "string", float: "double", int: "long"}
    for name, dtype in fields.items():
        schema.add(name, types[dtype])
    process = partial(_representatives, dataset=dataset, fields=tuple(fields))
    return segments.sparkSession.createDataFrame(windows.rdd.mapPartitions(process), schema)


def _landmarks(x, vpg, apg):
    """Locate the PPG, VPG and APG points from Table 6 on a common grid."""
    points = dict.fromkeys((*_LANDMARKS, "PPG_N_direct"))
    s = int(np.argmax(x))
    points.update(PPG_O=0, PPG_S=s)
    peaks, _ = signal.find_peaks(x[s:])
    peaks = peaks[(peaks > 10) & (len(x) - s - peaks >= 5)]
    if peaks.size:
        d = s + int(peaks[0])
        points["PPG_D"] = d
        direct, _ = signal.find_peaks(-x[s:d + 1])
        if direct.size:
            points["PPG_N_direct"] = s + int(direct[np.argmin(x[s + direct])])
        # Reproduce the source's label lookup on a sliced pandas Series.
        # A relative position outside the slice labels triggered APG fallback.
        notches, _ = signal.find_peaks(1e7 - x[s:d])
        if notches.size and notches.min() >= s:
            points["PPG_N"] = s + int(notches[np.argmax(x[notches])])

    stop = s + len(x) // 4
    peaks, _ = signal.find_peaks(vpg[:stop], width=3)
    if peaks.size:
        w = int(peaks[np.argmax(vpg[peaks])])
        points["VPG_w"] = w
        crossings = np.flatnonzero((vpg[w:-1] >= 0) & (vpg[w + 1:] <= 0))
        if crossings.size:
            i = w + int(crossings[0])
            points["VPG_x"] = i if abs(vpg[i]) <= abs(vpg[i + 1]) else i + 1
    for label, wave in (("VPG_y", -vpg), ("VPG_z", vpg)):
        peaks, _ = signal.find_peaks(wave[s:])
        if peaks.size:
            points[label] = s + int(peaks[0])

    peaks, _ = signal.find_peaks(apg[:stop])
    if not peaks.size:
        return points
    maximum = int(np.argmax(apg))
    a = maximum if maximum in peaks else int(peaks[0])
    points["APG_a"] = a
    section = apg[a:a + len(x) // 2]
    troughs, _ = signal.find_peaks(-section)
    if not troughs.size:
        return points
    minimum = int(np.argmin(section))
    b = a + (minimum if minimum in troughs else int(troughs[0]))
    points["APG_b"] = b
    for labels, wave in ((("APG_c", "APG_e"), apg), (("APG_d", "APG_f"), -apg)):
        peaks, _ = signal.find_peaks(wave[b:])
        for label, peak in zip(labels, peaks):
            points[label] = b + int(peak)
    # The original feature classes also use APG e and f as fallbacks.
    if points["PPG_N"] is None:
        points["PPG_N"] = points["APG_e"]
    if points["PPG_D"] is None:
        points["PPG_D"] = points["APG_f"]
    return points


def _round(value):
    return float(np.round(value, 4)) if value is not None and np.isfinite(value) else None


def _ratio(numerator, denominator):
    if numerator is not None and denominator:
        return _round(numerator / denominator)
    return None


def _area(signal_values, start, end):
    if start is not None and end is not None:
        return signal_values[start:end].sum()
    return None


def _amplitudes(out, x, vpg, apg, points):
    s, n, d = points["PPG_S"], points["PPG_N"], points["PPG_D"]
    w, y = points["VPG_w"], points["VPG_y"]
    a, b, c = points["APG_a"], points["APG_b"], points["APG_c"]
    for name, start, end in (
        ("OS", 0, s), ("ON", 0, n), ("Ow", 0, w), ("wS", w, s),
        ("SD", s, d), ("SO2", s, len(x)), ("NO2", n, len(x)), ("DO2", d, len(x)),
    ):
        out[name + "_area"] = _round(_area(x, start, end))
    out["RI"] = _ratio(out["SO2_area"], out["OS_area"])
    out["ON_NO2_area"] = _ratio(out["ON_area"], out["NO2_area"])
    out["SD_DO2_area"] = _ratio(out["SD_area"], out["DO2_area"])

    for label in _LANDMARKS:
        idx = points[label]
        if idx is None or label == "APG_f":
            continue
        letter = label[-1]
        name = {"S": "Sys", "D": "Dia"}.get(letter, letter)
        out["A" + name] = _round(x[idx])
        out["VPG_A" + ("S" if letter == "S" else name)] = _round(vpg[idx])
        if label.startswith("APG_"):
            out["APG_A" + letter] = _round(apg[idx])
    out["VPG_AO2"] = _round(vpg[-1])
    out["AI"] = _ratio(out["ADia"], out["ASys"])
    out["Ac_AS"] = _ratio(out["Ac"], out["ASys"])
    out["AN_AS"] = _ratio(out["AN"], out["ASys"])
    if d is not None:
        out["AD_AS_AS"] = _ratio(out["ADia"] - out["ASys"], out["ASys"])
    out["AS_S"] = _ratio(out["ASys"], s)
    out["AS_D"] = _ratio(out["ASys"], d)
    out["AN_N"] = _ratio(out["AN"], n)
    out["AS_HR_S"] = _ratio(out["ASys"], len(x) - s)
    if n is not None:
        out["AN_HR_N"] = _ratio(out["AN"], len(x) - n)

    out["VPG_Ac_Aw"] = _ratio(out["VPG_Ac"], out["VPG_Aw"])
    out["VPG_Ab_Aa"] = _ratio(out["VPG_Ab"], out["VPG_Aa"])
    ow, wy = _area(vpg, 0, w), _area(vpg, w, y)
    # The source getter computes w–y, then returns the previous O–w area.
    out["VPG_Ow_area"] = out["VPG_wy_area"] = _round(ow)
    out["VPG_wy_area_corrected"] = _round(wy)
    out["VPG_Sc_OO2_area"] = _ratio(_area(vpg, s, c), vpg.sum())
    out["VPG_Ow_wy_area"] = _ratio(ow, wy)
    for label in "bcde":
        out[f"APG_A{label}_Aa"] = _ratio(out["APG_A" + label], out["APG_Aa"])
    if all(out["APG_A" + label] is not None for label in "bcd"):
        delta = out["APG_Ac"] + out["APG_Ad"] - out["APG_Ab"]
        out["APG_index"] = _ratio(delta, out["APG_Aa"])
        out["APG_Ab_Ac_Ad_Aa"] = _ratio(-delta, out["APG_Aa"])
    oa, ab = _area(apg, 0, a), _area(apg, a, b)
    out["APG_Oa_area"], out["APG_ab_area"] = _round(oa), _round(ab)
    out["APG_Oa_ab_area"] = _ratio(oa, ab)
    for label in ("APG_Aa", "APG_Ab"):
        if out[label] is not None:
            out[label + "Mean"] = _round(abs(out[label] - apg.mean()))
    for name, wave in (("VPG", vpg), ("APG", apg)):
        out[name + "_OS_mean"] = _round(wave[:s].mean())
        out[name + "_SO2_mean"] = _round(wave[s:].mean())


def _frequency(out, x):
    spectrum = np.fft.rfft(x - x.mean())
    scale = 2 / len(x)
    amplitude = np.abs(spectrum) * scale
    out["P1"] = _round(np.angle(spectrum[1]) * scale)
    out["R1"] = _round(spectrum[1].real * scale)
    out["I1"] = _round(spectrum[1].imag * scale)
    for i in (2, 3):
        out[f"F1_F{i}"] = _ratio(out["F1"], _round(i * 100 / len(x)))
        # The source calls the frequency getter for both ratio families.
        out[f"A1_A{i}"] = out[f"F1_F{i}"]
        out[f"A1_A{i}_corrected"] = _ratio(out["A1"], _round(amplitude[i]))
    out["FFT0_2_area"] = _round(amplitude[:2].sum())
    out["FFT2_5_area"] = _round(amplitude[2:5].sum())
    out["FFT0_2_FFT2_5_area"] = _ratio(out["FFT0_2_area"], out["FFT2_5_area"])


def _timing(out, x, points):
    s, n, d = points["PPG_S"], points["PPG_N"], points["PPG_D"]
    for label, idx in (("DeltaT", d), ("Sc", points["APG_c"]), ("Sd", points["APG_d"])):
        if idx is not None:
            out[label] = abs(s - idx)
    for label, value in (("S", s), ("N", n), ("D", d), ("DeltaT", out["DeltaT"])):
        out[label + "_HR"] = _ratio(value, len(x))
    for fraction in _WIDTHS:
        up = int(np.count_nonzero(x[:s] >= fraction))
        down = int(np.count_nonzero(x[s:] >= fraction))
        values = (
            up + down, up, down, _ratio(up, down),
            _ratio(up, out["ASys"]), _ratio(up, out["ADia"]), _ratio(up, out["AN"]),
            _ratio(up, out["DeltaT"]), _ratio(up, len(x)),
        )
        out.update(zip(_width_columns(fraction), values))


def describe_pwa(pulse):
    """Return normalized PPG, VPG, APG, fiducials and 164 source descriptors.

    All three waveforms share the 100 Hz pulse grid. The source filters
    zero-padded first and second differences at 0.5–11 Hz. Durations and
    the legacy HR field count samples. A1_A2 and A1_A3 preserve frequency
    ratios, and VPG_wy_area repeats VPG_Ow_area. Their *_corrected fields
    give amplitude ratios and the w–y area. PPG_N retains the original
    label lookup and APG fallback for all notch-based descriptors. Use
    PPG_N_direct for the minimum detected between S and D. Missing landmarks
    and undefined ratios yield nulls.
    """
    out = dict.fromkeys((*_EXTRA, *PWA_FEATURES))
    raw = np.asarray(pulse, dtype=float)
    if raw.ndim != 1 or len(raw) <= 27 or not np.isfinite(raw).all() or np.ptp(raw) == 0:
        return out
    basic = pulse_features(raw)
    if basic["pulse_pw"] is None:
        return out
    x = (raw - raw.min()) / np.ptp(raw)
    vpg = band_pass_filter(np.r_[0, np.diff(x)], a=11)
    apg = band_pass_filter(np.r_[0, 0, np.diff(x, 2)], a=11)
    points = _landmarks(x, vpg, apg)
    out.update(ppg_normalized=_encode(x), vpg=_encode(vpg), apg=_encode(apg), **points)
    out.update(
        Mean=_round(x.mean()), Median=_round(np.median(x)), Q1=_round(np.percentile(x, 25)),
        Q3=_round(np.percentile(x, 75)),
    )
    out["IQR"] = _round(out["Q3"] - out["Q1"])
    for name, key in (
        ("mNPV", "mnpv"), ("AO_Mean", "peak_mean_gap"), ("F1", "f1"), ("A1", "a1"),
        ("STD", "std"), ("MAD", "mad"), ("Kurt", "pearson_kurtosis"), ("Skew", "skew"),
        ("Hx", "hx"), ("SEN", "normalized_amplitude_entropy"), ("K", "k_index_ratio"),
        ("SAreaK", "sarea_k"), ("DAreaK", "darea_k"), ("DT", "dt"), ("HR", "pw"),
    ):
        out[name] = basic["pulse_" + key]
    _amplitudes(out, x, vpg, apg, points)
    _frequency(out, x)
    _timing(out, x, points)
    for name in PWA_FEATURES:
        if out[name] is not None:
            out[name] = float(out[name])
    return out


def _pulse_descriptors(records, *, fields):
    for record in records:
        pulse = np.asarray(record.ppg_rep_pulse.split("|"), dtype=float)
        values = describe_pwa(pulse)
        yield tuple(record) + tuple(values[name] for name in fields)


def extract_pulse_features(pulses, dataset, *, partitions=None):
    """Read the persisted representative pulses and attach pulse-level features.

    Rows without a selected pulse are excluded. SBP and DBP are median
    labels in mmHg. The input pulse string survives unchanged.
    For the original single-source PWA files, supply the dataset explicitly.
    A missing subject_id remains null until a mapping is provided.
    """
    from pyspark.sql import functions as F, types as T

    if "dataset" not in pulses.columns:
        pulses = pulses.withColumn("dataset", F.lit(dataset))
    if "subject_id" not in pulses.columns:
        pulses = pulses.withColumn("subject_id", F.lit(None).cast("string"))
    windows = _windows(pulses, dataset, partitions)
    valid = F.col("ppg_rep_pulse").isNotNull() & ~F.col("ppg_rep_pulse").isin("", "e")
    source = windows.where(valid).select(
        "dataset", F.col("subject_id").cast("string").alias("subject_id"),
        F.col("subject_seg_id").cast("string").alias("subject_seg_id"),
        F.col("window_id").cast("long").alias("window_id"),
        F.col("sbp_median").cast("double").alias("sbp"),
        F.col("dbp_median").cast("double").alias("dbp"), "ppg_rep_pulse",
    )
    schema = T.StructType(list(source.schema.fields))
    fields = {**_EXTRA, **dict.fromkeys(PWA_FEATURES, "double")}
    for name, dtype in fields.items():
        schema.add(name, dtype)
    process = partial(_pulse_descriptors, fields=tuple(fields))
    return pulses.sparkSession.createDataFrame(source.rdd.mapPartitions(process), schema)
