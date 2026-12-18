"""Spark SQL selection and summaries for SegmentDB feature rows."""

import math

from .preprocessing import SOURCES


# Table 4: PPG SNR (dB), PPG autocorrelation, optional ABP SNR and AC.
QUALITY = {
    "mimic-iii": (11.34, 0.7, 9.90297, 0.4),
    "vitaldb": (1.6532, 0.6, 27.5, 0.5),
    "bcg": (2.955, 0.2, 3.059, 0.2),
    "ring-bp-dynamic": (3.07, 0.6),
    "queensland": (7.923, 0.6),
}

# Historical SQL examples used the unlogged Welch power ratio and slightly
# different numeric cutoffs. Keep them separate from the printed table.
CLUSTER_QUALITY = {
    **QUALITY,
    "mimic-iii": (11.34, 0.7, 9.903, 0.4),
    "vitaldb": (1.652, 0.6, 27.5, 0.5),
    "queensland": (7.023, 0.6),
}

_SBP_RANGE = "sbp_median BETWEEN 70 AND 220"
_DBP_RANGE = "dbp_median BETWEEN 40 AND 140"
_VALID_SBP = "abs(sbp_median) < double('Infinity') AND sbp_median <> -99999"
_VALID_DBP = "abs(dbp_median) < double('Infinity') AND dbp_median <> -99999"


def _source(frame, dataset):
    if dataset not in SOURCES:
        raise ValueError(f"Unknown dataset {dataset!r}")
    if "dataset" in frame.columns:
        return frame.where(frame["dataset"] == dataset)
    return frame


def _complete_bp(dataset):
    if len(SOURCES[dataset].columns) == 2:
        return "abp_empty_ratio = 0"
    return "sbp_empty_ratio = 0 AND dbp_empty_ratio = 0"


def _minimum(value):
    if not math.isfinite(value) or value < 0:
        raise ValueError("min_sbp_std must be finite and nonnegative")
    return float(value)


def high_quality(frame, dataset, *, min_sbp_std=None, window_seconds=30, profile="paper"):
    """Select complete windows using the inclusive Table 4 quality thresholds.

    AC is the autocorrelation peak (*_ypeak). The optional lower bound
    min_sbp_std applies within each window, as in the SQL example on page 8.
    Table 4 was derived with 30-second windows at 100 Hz. Set window_seconds
    explicitly to apply the same thresholds to a different window length.
    The cluster profile follows the original SQL examples using linear SNR
    and no explicit length condition. It accepts partial tails.
    """
    if dataset not in QUALITY:
        raise ValueError(f"Table 4 has no thresholds for {dataset!r}")
    if type(window_seconds) is not int or not 1 <= window_seconds <= 30:
        raise ValueError("window_seconds must be a whole number from 1 to 30")
    source = _source(frame, dataset)
    if profile not in ("paper", "cluster"):
        raise ValueError("profile must be paper or cluster")
    cutoffs = CLUSTER_QUALITY if profile == "cluster" else QUALITY
    snr, ac, *abp = cutoffs[dataset]
    suffix = "_linear" if profile == "cluster" else ""
    params = {"snr": snr, "ac": ac}
    # Spark orders NaN above all numbers, including positive infinity.
    conditions = [
        "ppg_empty_ratio = 0",
        f"ppg_snr{suffix} >= :snr AND ppg_snr{suffix} < double('Infinity')",
        "ppg_ypeak >= :ac AND ppg_ypeak < double('Infinity')",
        _complete_bp(dataset),
        _SBP_RANGE,
        _DBP_RANGE,
    ]
    if profile == "paper":
        params["samples"] = 100 * window_seconds
        conditions.append("ppg_length = :samples")
    if abp:
        params.update(abp_snr=abp[0], abp_ac=abp[1])
        conditions.extend([
            f"abp_snr{suffix} >= :abp_snr AND abp_snr{suffix} < double('Infinity')",
            "abp_ypeak >= :abp_ac AND abp_ypeak < double('Infinity')",
        ])
    if min_sbp_std is not None:
        params["minimum"] = _minimum(min_sbp_std)
        conditions.append("sbp_std >= :minimum AND sbp_std < double('Infinity')")
    return frame.sparkSession.sql(
        "SELECT * FROM {source} WHERE " + " AND ".join(conditions),
        args=params, source=source,
    )


def subject_cohort(frame, dataset, *, min_sbp_std):
    """Keep all rows of subjects with sufficient between-window SBP variation.

    Supply a subject_id column from a verified recording-to-subject mapping.
    At least two valid window medians per subject are needed for sample SD
    in mmHg. Apply high_quality first to restrict which windows contribute.
    """
    source = _source(frame, dataset)
    if "subject_id" not in source.columns:
        raise ValueError("Join a recording-to-subject mapping with subject_id first")
    return frame.sparkSession.sql(
        f"""
        SELECT s.* FROM {{source}} AS s
        LEFT SEMI JOIN (
            SELECT subject_id FROM {{source}}
            WHERE trim(cast(subject_id AS string)) <> '' AND {_VALID_SBP}
            GROUP BY subject_id
            HAVING count(*) >= 2 AND stddev_samp(sbp_median) >= :minimum
        ) AS cohort ON s.subject_id = cohort.subject_id
        """,
        args={"minimum": _minimum(min_sbp_std)}, source=source,
    )


def quality_report(frame, dataset):
    """Return one row of Table 3-style counts for the requested dataset.

    With no dataset column, the caller supplies one source at a time.
    Subjects are counted only from mapped, nonblank subject_id values.
    Completeness counts windows without missing samples regardless of length.
    BP availability requires both medians. Pulse detection needs two valleys,
    while pulse extraction requires a representative pulse with positive width.
    """
    source = _source(frame, dataset)
    subjects = "cast(NULL AS bigint)"
    if "subject_id" in source.columns:
        subjects = "nullif(count(DISTINCT nullif(trim(cast(subject_id AS string)), '')), 0)"
    bp = _complete_bp(dataset)
    extracted = "cast(NULL AS bigint)"
    if "pulse_pw" in source.columns:
        extracted = "count_if(pulse_pw > 0 AND pulse_pw < double('Infinity'))"
    elif "ppg_rep_pulse" in source.columns:
        extracted = "count_if(ppg_rep_pulse NOT IN ('', 'e'))"
    return frame.sparkSession.sql(
        f"""
        SELECT :dataset AS dataset,
               count(*) AS segments,
               count(DISTINCT subject_seg_id) AS recordings,
               {subjects} AS subjects,
               count_if(ppg_empty_ratio = 0 AND {bp}) AS complete_segments,
               count_if(ppg_empty_ratio = 0) AS complete_ppg,
               count_if({bp}) AS complete_bp,
               count_if({_SBP_RANGE}) AS sbp_in_range,
               count_if({_DBP_RANGE}) AS dbp_in_range,
               count_if({_VALID_SBP} AND {_VALID_DBP}) AS bp_available,
               count_if(ppg_valley_num >= 2) AS pulse_detected,
               {extracted} AS pulse_extracted
        FROM {{source}}
        """,
        args={"dataset": dataset}, source=source,
    )
