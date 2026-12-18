# SegmentDB on PySpark

The [job runner](../segmentdb/warehouse.py) follows the layers in [Figure 1 of the paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC13875008/#F1). You can rerun selection and analysis against stored features without decoding the recordings or repeating the signal processing.

| Study workflow | Original job families | Public implementation |
|:--|:--|:--|
| Raw samples and recording identities | `*_add_id.py` and input readers | [CSV readers and subject selection](../segmentdb/ingest.py) |
| Dataset-specific segmentation | `*_segmentation.py` | [Distributed grouping](../segmentdb/segmentation.py) and [sampling rates and units](../segmentdb/preprocessing.py) |
| Statistics and HRV | `*_stats_features.py`, `*_hrv_features.py` | [Partition iterator and Spark schema](../segmentdb/spark_features.py) calling [signal](../segmentdb/features.py) and [HRV](../segmentdb/hrv.py) functions |
| Pulse wave analysis | `*_pwa.py`, `*_extract_pulse_features.py` | [Pulse selection and descriptors](../segmentdb/pulse.py) |
| Clean data and application-specific subsets | `pyspark_create_*subsets*.py` | [Quality filters, cohort selection and counts](../segmentdb/subsets.py) |
| Feature–blood pressure analysis | `pyspark_segmentwise_*`, `pyspark_subjectwise_*` | [Pearson correlations](../segmentdb/analysis.py) |

The public implementation shares the segmentation logic across datasets and computes the requested descriptors in one pass over a partition. It covers database construction and feature analysis. Reproducing the paper's full cohorts and downstream model results also requires the underlying datasets, cohort mappings and training protocols.

## Run on a cluster

Install the same package and dependencies on the driver and executors, for example with `python -m pip install ".[spark,hrv]"` in the environment used by each node. The code targets Spark 3.5. Choose the master, deployment mode, executor resources and Hadoop configuration for your cluster. Use paths visible to the workers.

This example uses YARN and the configured default HDFS authority. Run the commands from the repository root. Each output needs a new path. Spark's default write mode protects existing results.

```bash
root=hdfs:///datasets/segmentdb/vitaldb
job=segmentdb/warehouse.py

spark-submit --master yarn "$job" segment vitaldb "$root/raw" "$root/segments" --layout vitaldb
spark-submit --master yarn "$job" features vitaldb "$root/segments" "$root/features" --hrv
spark-submit --master yarn "$job" summary vitaldb "$root/features" "$root/counts"
spark-submit --master yarn "$job" select vitaldb "$root/features" "$root/clean"
spark-submit --master yarn "$job" correlate vitaldb "$root/clean" "$root/subject-pcc" --level subject
spark-submit --master yarn "$job" correlate vitaldb "$root/clean" "$root/segment-pcc" --level segment
```

For local runs use `python -m segmentdb.warehouse` with the same job arguments. The [two-recording demo](../examples/spark_real_signals.py) runs the first, second and fourth commands on local Spark using small public examples and the indexed layout. The short examples test the signal path only.

## Choose a sample layout

All layouts start from CSV exports with headers and the [aligned channels and units](../README.md#datasets). Use de-identified keys. Keep one row per sampling instant and leave missing measurements empty. The file-based readers use the numeric order column to sort each recording, then number the rows consecutively. Dropping missing rows before import compresses time.

| `segment` option | Required inputs |
|:--|:--|
| `--layout indexed` (default) | Each row carries `subject_seg_id`, a zero-based integer `index` within the recording and optionally `subject_id`. One recording may span files. |
| `--layout recordings` | One CSV per recording. The relative file stem identifies the recording. Use `--order-col time` for a numeric time column or keep the default `index`. Use `--subject-col person` for an explicit mapping column. |
| `--layout mimic-iii` | One `<subject>/<recording>.csv` per recording with `PPG`, `ABP` and the order column at 125 Hz. The subject folder supplies the mapping. |
| `--layout vitaldb` | A `vital_info/clinical_data.csv` with `subjectid`, `caseid`, `available`, plus `art_ppg_files/caseid_<n>_art_ppg.csv` with the order column and both aligned 100 Hz tracks. |

The **MIMIC-III** adapter interprets the study's 30-minute minimum as 225,000 simultaneous finite PPG and ABP samples across a subject's recordings. A semi-join retains all rows for eligible subjects, including gaps. The **VitalDB** adapter takes the smallest numeric case ID with `available = 1` for each subject, then joins that case to the waveform files. If that file is missing, the subject is excluded. The indexed and generic recordings layouts leave eligibility decisions to the caller.

## Inspect the stored layers

- **Segments** have a `dataset`, optional `subject_id`, `subject_seg_id` for the recording, and zero-based `window_id`. The recording key must be unique within a dataset. The waveforms are pipe-separated values with companion length columns. A group contains at most one window when the input indices are valid.
- **Features** retain those columns. The worker streams windows from its partition, extracts quality measures and BP labels, computes a representative pulse and optionally adds the Table 5 HRV columns. Use `--partitions N` to redistribute work by recording and window before extraction.
- **Selected rows** retain the feature schema. Change `select` options and write another path to compare cohorts. Use `summary` on either features or selected rows to compare counts.

The default window is 30 seconds. Use `--window-seconds 5` or `--window-seconds 10` on both `segment` and `select` to explore shorter windows. Table 4 thresholds were defined for 30 seconds. Segmentation keeps partial tails yielding at least one output sample. Selection requires a full window. PPG-BP uses one 2.1-second clip per recording and has no Table 4 filter.

When opening the partitioned data in another Spark session, disable inference of numeric recording keys to preserve leading zeros.

```python
from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()
spark.conf.set("spark.sql.sources.partitionColumnTypeInference.enabled", "false")
root = "hdfs:///datasets/segmentdb/vitaldb"
spark.read.parquet(f"{root}/counts").show(truncate=False)
spark.read.parquet(f"{root}/clean").createOrReplaceTempView("clean")
spark.sql("""
    SELECT dataset, count(*) AS windows, count(DISTINCT subject_id) AS subjects,
           avg(sbp_median) AS mean_sbp, avg(dbp_median) AS mean_dbp
    FROM clean GROUP BY dataset
""").show()
```

## Select and analyze a cohort

The [Table 4 filters](../README.md#spark-pipeline) use SNR in dB and the autocorrelation peak (`*_ypeak`). The following example adds study-specific criteria to the SQL query. The numbers 2 and 5 are examples chosen for this command.

```bash
python -m segmentdb.warehouse select vitaldb features/ variable-bp/ \
  --min-sbp-std 2 --where "pulse_pw > 0" --min-subject-sbp-std 5
```

1. `--min-sbp-std` limits the standard deviation of systolic readings **inside each window**. The optional `--where` argument accepts a Spark SQL predicate over feature columns.
2. `--min-subject-sbp-std` then uses the **sample standard deviation of window medians per subject**. At least two valid medians are required. A left semi-join keeps all surviving windows for the selected subjects.
3. For subject-level work check `subjects` in the summary first. A null value means there are no mapped subjects. Missing or blank subject IDs are excluded from subject selection and subject correlations.

The summary gives Table 3-style counts. Completeness checks for missing samples, BP availability requires both medians, pulse detection requires at least two PPG valleys, and pulse extraction requires a positive representative pulse width. These counts depend on the input cohort and window length.

The correlation job uses available HRV columns by default. Supply `--features ppg_mean_hr ppg_rmssd` to narrow the analysis. The result contains `dataset`, `level`, `feature`, `target`, `n` and `pcc`. Undefined correlations are null.

| Level | Calculation | Meaning of `n` |
|:--|:--|:--|
| `segment` (Figure 7) | Compute one Pearson coefficient per feature and BP target, requiring both medians in range. | Valid window pairs |
| `subject` (Figure 6) | Filter each BP target independently, calculate a coefficient per subject, then average defined coefficients with equal subject weights. | Subjects with a defined coefficient |

Choose the input cohort explicitly. For example, using `clean` as above restricts both analyses to quality-selected windows. Running on `features` applies only the analysis filters.
