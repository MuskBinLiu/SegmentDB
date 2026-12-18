"""Distributed feature–blood pressure correlations for Figures 6 and 7."""

from pyspark.sql import functions as F

from .hrv import HRV_TYPES


_RANGES = {"sbp_median": (70, 220), "dbp_median": (40, 140)}


def _finite(value):
    return ~F.isnan(value) & (F.abs(value) < float("inf"))


def correlations(frame, *, level="segment", features=None):
    """Calculate Pearson correlations on the supplied SegmentDB windows.

    By default use the Table 5 HRV columns present in the frame. For Fig. 7
    both pressures must be in range. For Fig. 6 each target is filtered
    independently, then correlations from distinct subjects have equal weight.
    Rows without an explicit subject ID only participate in segment analysis.

    Return dataset, level, feature, target, n and pcc. The count n is the
    number of valid segment pairs or subjects with a defined coefficient.
    Undefined coefficients are null. PPG-BP short clips are excluded.
    """
    if level not in ("segment", "subject"):
        raise ValueError("level must be 'segment' or 'subject'")
    if features is None:
        features = [name for name in HRV_TYPES if name in frame.columns]
    elif isinstance(features, str):
        features = [features]
    features = list(dict.fromkeys(features))
    if not features:
        raise ValueError("No features selected. Extract HRV features or specify columns.")

    keys = ["dataset", "subject_id"] if level == "subject" else ["dataset"]
    missing = set(keys + features + list(_RANGES)) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing columns for {level} analysis: {', '.join(sorted(missing))}")

    rows = frame.where(F.col("dataset") != "ppg-bp")
    valid = {name: F.col(name).between(*bounds) for name, bounds in _RANGES.items()}
    if level == "subject":
        rows = rows.where(F.length(F.trim("subject_id")) > 0)
    else:
        rows = rows.where(valid["sbp_median"] & valid["dbp_median"])

    # Aggregate all features together before expanding to long form. This
    # avoids repeating a scan or multiplying the raw windows by 64.
    metrics = []
    for feature in features:
        raw = F.col(feature).cast("double")
        value = F.when(_finite(raw) & (raw != -99999.0), raw)
        for target in _RANGES:
            x = F.when(valid[target], value) if level == "subject" else value
            y = F.when(x.isNotNull(), F.col(target))
            # Spark's corr can raise on constant inputs in ANSI mode. Use
            # the same valid pairs in all three moments of Eq. 6.
            r = F.try_divide(
                F.covar_pop(x, y), F.stddev_pop(x) * F.stddev_pop(y),
            )
            metrics.append(F.struct(
                F.lit(feature).alias("feature"),
                F.lit(target).alias("target"),
                r.alias("r"),
                F.count(x).alias("n"),
            ))

    # Roundoff can put a perfectly linear pair just beyond +/-1.
    bounded = F.greatest(F.lit(-1.0), F.least(F.lit(1.0), F.col("r")))
    results = (
        rows.groupBy(*keys).agg(F.array(*metrics).alias("metrics"))
        .select("dataset", F.explode("metrics").alias("metric"))
        .select("dataset", "metric.*")
        .withColumn("pcc", F.when(_finite(F.col("r")), bounded))
    )
    if level == "subject":
        results = results.groupBy("dataset", "feature", "target").agg(
            F.count("pcc").alias("n"), F.avg("pcc").alias("pcc"),
        )
    return results.select(
        "dataset", F.lit(level).alias("level"), "feature", "target", "n", "pcc",
    )
