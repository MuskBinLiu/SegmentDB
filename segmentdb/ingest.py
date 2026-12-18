"""Read aligned waveform exports into the sample layout used by build_segments."""

import csv
import io
import math
import re
from urllib.parse import urlsplit

from pyspark.sql import Window, functions as F, types as T

from .preprocessing import SOURCES


def _csv(spark, path, pattern="*.csv"):
    # Keep identifiers as strings and reject files with mismatched headers.
    return spark.read.csv(
        str(path), header=True, enforceSchema=False, mode="FAILFAST",
        recursiveFileLookup=True, pathGlobFilter=pattern,
    )


def _recording_id(spark, path):
    # Use the same filesystem as Spark, including for relative HDFS paths.
    source = spark._jvm.org.apache.hadoop.fs.Path(str(path))
    fs = source.getFileSystem(spark._jsc.hadoopConfiguration())
    root = fs.makeQualified(source)
    if fs.isFile(source):
        root = root.getParent()
    prefix = urlsplit(root.toUri().toASCIIString()).path.rstrip("/")
    return F.regexp_extract(F.input_file_name(), re.escape(prefix) + r"/(.+)\.csv$", 1)


def _file_order(spark, path, pattern, recording, channels, subject_col):
    """Carry the CSV row offset through shuffles, like the whole-file MIMIC job."""
    files = spark.read.text(
        str(path), wholetext=True, recursiveFileLookup=True, pathGlobFilter=pattern,
    ).select(recording.alias("recording"), "value")
    names = [*channels]
    schema = T.StructType().add("subject_seg_id", "string").add("_order", "long")
    for channel in channels:
        schema.add(channel, "string")
    if subject_col is not None:
        names.append(subject_col)
        schema.add("subject_id", "string")

    def read_partition(records):
        for key, text in records:
            reader = csv.reader(io.StringIO(text.lstrip("\ufeff")), strict=True)
            header = next(reader, [])
            if any(header.count(name) != 1 for name in names):
                raise ValueError(f"Expected each CSV column exactly once: {names}")
            positions = [header.index(name) for name in names]
            for offset, values in enumerate(reader):
                if len(values) != len(header):
                    raise ValueError("Incomplete CSV row. Keep empty fields for missing samples")
                yield key, offset, *(values[i].strip() or None for i in positions)

    return spark.createDataFrame(files.rdd.mapPartitions(read_partition), schema)


def _waveforms(spark, path, recording, dataset, order_col, subject_col=None, pattern="*.csv"):
    channels = SOURCES[dataset].columns
    if order_col is None:
        return _file_order(spark, path, pattern, recording, channels, subject_col)
    frame = _csv(spark, path, pattern)
    names = [order_col, *channels]
    if subject_col is not None:
        names.append(subject_col)
    for name in names:
        if name not in frame.columns:
            raise ValueError(f"Missing CSV column {name!r} for {dataset}")
    # Decimal ordering also works for fractional timestamps and large counters.
    fields = [
        recording.alias("subject_seg_id"),
        frame[order_col].cast("decimal(38,12)").alias("_order"),
        *(frame[name] for name in channels),
    ]
    if subject_col is not None:
        fields.append(F.trim(frame[subject_col]).alias("subject_id"))
    return frame.select(*fields)


def _index(rows):
    window = Window.partitionBy("subject_seg_id").orderBy("_order")
    order = F.col("_order")
    index = F.when(
        order.isNull() | (order == F.lag(order).over(window)),
        F.raise_error("Sample order must be numeric and unique per recording"),
    ).when(
        F.col("subject_seg_id") == "", F.raise_error("Cannot determine recording ID")
    )
    if "subject_id" in rows.columns:
        subject = F.col("subject_id")
        index = index.when(
            subject.isNull() | (subject == "") | (subject != F.lag(subject).over(window)),
            F.raise_error("Expected one nonempty subject ID per recording"),
        )
    index = index.otherwise((F.row_number().over(window) - 1).cast("long"))
    return rows.withColumn("index", index).drop("_order")


def load_recordings(spark, path, dataset, *, order_col, subject_col=None, pattern="*.csv"):
    """Read a header CSV per recording, with a numeric sample order column.

    Each recording ID is the file stem, including any subdirectories below
    the input directory. A subject ID is retained only if explicitly supplied.
    Input rows must be aligned samples at the rate declared in SOURCES.
    Set order_col=None only for chronologically ordered exports without an
    index. That mode loads one complete file at a time on each worker.
    Use pattern="data.csv" to select Ring recordings beside metadata files.
    """
    recording = _recording_id(spark, path)
    return _index(_waveforms(spark, path, recording, dataset, order_col, subject_col, pattern))


def load_mimic(spark, root, *, order_col="index", min_minutes=30):
    """Read MIMIC-III exports in <deidentified subject>/<recording>.csv.

    Interpret the paper's 30-minute criterion as 225,000 simultaneous
    finite PPG and ABP samples across a subject's 125 Hz recordings.
    Set min_minutes=0 to skip this selection. Each CSV must retain one
    row per sample, with gaps represented by missing channel values.
    """
    if not math.isfinite(min_minutes) or min_minutes < 0:
        raise ValueError("min_minutes must be nonnegative and finite")
    rows = _waveforms(spark, root, _recording_id(spark, root), "mimic-iii", order_col)
    recording = F.col("subject_seg_id")
    rows = rows.withColumn(
        "subject_id",
        F.when(recording.rlike("^[^/]+/[^/]+$"), F.substring_index(recording, "/", 1))
        .otherwise(F.raise_error("Expected <subject>/<recording>.csv for MIMIC-III")),
    )
    if min_minutes:
        required = math.ceil(min_minutes * (60 * SOURCES["mimic-iii"].fs))
        # In Spark, NaN sorts above +Infinity. Nulls also fail this predicate.
        ppg = F.abs(F.expr("try_cast(PPG AS DOUBLE)"))
        abp = F.abs(F.expr("try_cast(ABP AS DOUBLE)"))
        paired = (ppg < math.inf) & (abp < math.inf)
        eligible = rows.where(paired).groupBy("subject_id").count().where(F.col("count") >= required)
        # Retain even unpaired samples so missing values never shift a window.
        rows = rows.join(eligible, "subject_id", "left_semi")
    return _index(rows)


def load_vitaldb(spark, root, *, order_col="index"):
    """Read the VitalDB 100 Hz export with at most one case per subject.

    Among available clinical rows, choose the lowest numeric case ID per
    subject before matching waveform files. A missing selected file excludes
    the subject, as in the original VitalDB segmentation job.
    """
    root = str(root).rstrip("/\\")
    clinical = _csv(spark, root + "/vital_info/clinical_data.csv")
    raw_case = F.trim("caseid")
    case = F.when(raw_case.rlike("^[0-9]+$"), raw_case.cast("long")).otherwise(
        F.raise_error("Expected a numeric VitalDB caseid")
    )
    selected = (
        clinical.where(F.trim("available").cast("double") == 1)
        .groupBy(F.trim("subjectid").alias("subject_id"))
        .agg(F.min(case).alias("caseid"))
        .select(
            "subject_id",
            F.concat(F.lit("caseid_"), "caseid", F.lit("_art_ppg")).alias("subject_seg_id"),
        )
    )
    recording = F.regexp_extract(F.input_file_name(), r"/(caseid_[0-9]+_art_ppg)\.csv$", 1)
    samples = _waveforms(spark, root + "/art_ppg_files", recording, "vitaldb", order_col,
                         pattern="caseid_*_art_ppg.csv")
    return _index(samples.join(selected, "subject_seg_id", "inner"))
