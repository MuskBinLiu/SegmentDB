"""PySpark evaluation of held-out pulse–BP predictions, Eqs. 9–13."""

from pyspark.sql import functions as F


_KEYS = ("dataset", "model", "target")
_SCORES = ("me", "mae", "sde", "std", "rmse", "r")


def _scores(frame, *, by_subject):
    keys = [*_KEYS, "subject_id"] if by_subject else list(_KEYS)
    missing = set(keys + ["label", "prediction"]) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing prediction columns: {', '.join(sorted(missing))}")

    rows = frame.select(
        *keys,
        F.col("label").cast("double").alias("label"),
        F.col("prediction").cast("double").alias("prediction"),
    )
    if by_subject:
        rows = rows.where(F.length(F.trim("subject_id")) > 0)
    # A prediction outside the reference BP range still counts as an error.
    for name in ("label", "prediction"):
        value = F.col(name)
        rows = rows.where((F.abs(value) < float("inf")) & (value != -99999.0))

    actual, predicted = F.col("label"), F.col("prediction")
    error = predicted - actual
    # Constant values give undefined Pearson R, including the single cuff
    # reading shared by all clips from one PPG-BP subject.
    r = F.try_divide(
        F.covar_pop(predicted, actual), F.stddev_pop(predicted) * F.stddev_pop(actual),
    )
    metrics = [
        F.count("*").alias("n"),
        F.avg(error).alias("me"),
        F.avg(F.abs(error)).alias("mae"),
        F.stddev_samp(error).alias("sde"),
        F.stddev_pop(error).alias("std"),
        F.sqrt(F.avg(error * error)).alias("rmse"),
        r.alias("r"),
    ]
    if not by_subject:
        for threshold in (5, 10, 15):
            hits = F.count_if(F.abs(error) <= threshold)
            metrics.append((100.0 * hits / F.count("*")).alias(f"cpe{threshold}"))
    result = rows.groupBy(*keys).agg(*metrics)
    # Clamp floating-point roundoff without converting missing R into +1.
    return result.withColumn("r", F.when(
        F.abs("r") < float("inf"), F.greatest(F.lit(-1.0), F.least(F.lit(1.0), "r")),
    ))


def subject_metrics(frame):
    """Return one score row per dataset, model, target and mapped subject.

    Pool recordings by explicit subject_id. Exclude missing or blank IDs.
    The count n is the number of usable predictions within that subject.
    """
    return _scores(frame, by_subject=True)


def evaluate_predictions(frame, *, level="segment"):
    """Evaluate held-out predictions by dataset, model and target.

    Each row must contain dataset, model, target, label and prediction.
    Use a separate row per SBP or DBP prediction, with values in mmHg.
    Null, nonfinite and legacy -99999 values are omitted. No BP range
    filtering or train/test splitting is performed here.

    sde uses the sample SD of errors from Eq. 10. std uses the population
    SD from the original model evaluation scripts. Segment mode pools valid
    pairs (n) and includes the three cumulative error percentages and Table 9
    BHS grade. Subject mode averages each defined score
    across subjects with equal weight. n counts subjects, while n_sde
    and n_r count subjects with defined SDE and R respectively.
    """
    if level == "subject":
        result = subject_metrics(frame).groupBy(*_KEYS).agg(
            F.count("*").alias("n"),
            *(F.avg(name).alias(name) for name in _SCORES),
            F.count("sde").alias("n_sde"),
            F.count("r").alias("n_r"),
        )
    elif level == "segment":
        c5, c10, c15 = (F.col(f"cpe{i}") for i in (5, 10, 15))
        grade = (
            F.when((c5 >= 60) & (c10 >= 85) & (c15 >= 95), "A")
            .when((c5 >= 50) & (c10 >= 75) & (c15 >= 90), "B")
            .when((c5 >= 40) & (c10 >= 65) & (c15 >= 85), "C")
            .otherwise("D")
        )
        result = _scores(frame, by_subject=False).withColumn("bhs_grade", grade)
    else:
        raise ValueError("level must be 'segment' or 'subject'")
    return result.withColumn("level", F.lit(level))
