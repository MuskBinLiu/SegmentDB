# SegmentDB on PySpark

The [job runner](../segmentdb/warehouse.py) follows the layers in [Figure 1 of the paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC13875008/#F1). You can rerun selection and analysis against stored features without decoding the recordings or repeating the signal processing.

| Study workflow | Original job families | Public implementation |
|:--|:--|:--|
| Raw samples and recording identities | `*_add_id.py` and input readers | [CSV readers and subject selection](../segmentdb/ingest.py) |
| Dataset-specific segmentation | `*_segmentation.py` | [Distributed grouping](../segmentdb/segmentation.py) and [sampling rates and units](../segmentdb/preprocessing.py) |
| Statistics and HRV | `*_stats_features.py`, `*_hrv_features.py` | [Partition iterators and Spark schemas](../segmentdb/spark_features.py) calling [signal](../segmentdb/features.py) and [HRV](../segmentdb/hrv.py) functions |
| Alternative BP detector | `*_extract_bp.py` | [Multiscale peak and valley detection](../segmentdb/bp.py) |
| Pulse wave analysis | `*_pwa.py`, `*_extract_pulse_features.py` | [Two Spark stages](../segmentdb/pwa.py) and [pulse selection](../segmentdb/pulse.py) |
| Clean data and application-specific subsets | `pyspark_create_*subsets*.py` | [Quality filters, cohort selection and counts](../segmentdb/subsets.py) |
| Distributions and examples | `pyspark_*analysis.py`, `pyspark_bucketizer.py` | [Spark aggregation and bucketing](../segmentdb/distributions.py) and [analysis notebook](../examples/analysis.ipynb) |
| Feature–blood pressure analysis | `pyspark_segmentwise_*`, `pyspark_subjectwise_*` | [Pearson correlations](../segmentdb/analysis.py) |
| Generalization | Model-specific training and evaluation scripts | [CPU regressors](../segmentdb/modeling.py) and [Spark evaluation](../segmentdb/evaluation.py) |

Each row in the table points to a portable implementation of the corresponding study jobs. Dataset-specific processing shares a common command line. File locations, master, executor resources and credentials stay in the deployment environment. The original recordings, subject mappings, fitted models and historical split are outside this release.

## Run on a cluster

Install the same package and dependencies on the driver and executors, for example with `python -m pip install ".[spark,hrv]"` in the environment used by each node. The code targets Spark 3.5. Choose the master, deployment mode, executor resources and Hadoop configuration for your cluster. Use paths visible to the workers.

This example uses YARN and the configured default HDFS authority. Run the commands from the repository root. Each output needs a new path. Spark's default write mode protects existing results.

```bash
root=hdfs:///datasets/segmentdb/vitaldb
job=segmentdb/warehouse.py

spark-submit --master yarn "$job" segment vitaldb "$root/raw" "$root/segments" --layout vitaldb
spark-submit --master yarn "$job" stats vitaldb "$root/segments" "$root/stats"
spark-submit --master yarn "$job" hrv vitaldb "$root/segments" "$root/hrv"
spark-submit --master yarn "$job" table3 vitaldb "$root/stats" "$root/counts"
spark-submit --master yarn "$job" select vitaldb "$root/stats" "$root/clean" --profile cluster
spark-submit --master yarn "$job" pulses vitaldb "$root/clean" "$root/pulses"
spark-submit --master yarn "$job" pulse-features vitaldb "$root/pulses" "$root/descriptors"
spark-submit --master yarn "$job" correlate vitaldb "$root/hrv" "$root/subject-pcc" --level subject
spark-submit --master yarn "$job" correlate vitaldb "$root/hrv" "$root/segment-pcc" --level segment
```

For local runs use `python -m segmentdb.warehouse` with the same job arguments. The [two-recording demo](../examples/spark_real_signals.py) uses the indexed input layout and the paper selection profile. Run `python examples/spark_real_signals.py --hrv --output demo` to keep its layers for [interactive analysis](../examples/analysis.ipynb). One clip per dataset suffices for waveform inspection but cannot yield the study's cohort statistics.

## Choose a sample layout

All layouts start from CSV exports with headers and the [aligned channels and units](../README.md#datasets). Use de-identified keys. Keep one row per sampling instant and leave missing measurements empty. The file-based readers use the numeric order column to sort each recording, then number the rows consecutively. Dropping missing rows before import compresses time.

| `segment` option | Required inputs |
|:--|:--|
| `--layout indexed` (default) | Each row carries `subject_seg_id`, a zero-based integer `index` within the recording and optionally `subject_id`. One recording may span files. |
| `--layout recordings` | One CSV per recording. The relative file stem identifies the recording. Use `--order-col time` for a numeric time column or keep the default `index`. Use `--subject-col person` for an explicit mapping column. |
| `--layout mimic-iii` | One `<subject>/<recording>.csv` per recording with `PPG`, `ABP` and the order column at 125 Hz. The subject folder supplies the mapping. |
| `--layout vitaldb` | A `vital_info/clinical_data.csv` with `subjectid`, `caseid`, `available`, plus `art_ppg_files/caseid_<n>_art_ppg.csv` with the order column and both aligned 100 Hz tracks. |

The **MIMIC-III** adapter interprets the study's 30-minute minimum as 225,000 simultaneous finite PPG and ABP samples across a subject's recordings. A semi-join retains all rows for eligible subjects, including gaps. The **VitalDB** adapter takes the smallest numeric case ID with `available = 1` for each subject, then joins that case to the waveform files. If that file is missing, the subject is excluded. The indexed and generic recordings layouts leave eligibility decisions to the caller.

If a source export has no numeric sample order column, use `--file-order` with a file-based layout. The worker reads the entire CSV before assigning row offsets, so the largest file must fit on a worker. Use `--pattern` to keep sidecar files out of the recordings layout. These examples show alternative inputs.

```bash
python -m segmentdb.warehouse segment mimic-iii raw/mimic/ mimic-segments/ --layout mimic-iii --file-order
python -m segmentdb.warehouse segment bcg raw/bcg/ bcg-segments/ --layout recordings --pattern '*_info.csv' --file-order
python -m segmentdb.warehouse import-segments vitaldb legacy-parquet/ segments/
```

The last command accepts the original 100 Hz Parquet layout with recording and window IDs, pipe-delimited `PPG_ws` and `ABP_ws` (or `SBP_ws` and `DBP_ws`) plus corresponding `*_length` columns. Read the partition root. The adapter validates the stored lengths and does no resampling. Short PPG-BP clips and unresampled debug exports are excluded from this import.

## Inspect the stored layers

- **Segments** have a `dataset`, optional `subject_id`, `subject_seg_id` for the recording, and zero-based `window_id`. The recording key must be unique within a dataset. The waveforms are pipe-separated values with companion length columns. A group contains at most one window when the input indices are valid.
- **Statistics** retain the segment columns. The worker streams windows from its partition and extracts quality measures and BP labels. Use `--partitions N` to redistribute work by recording and window before extraction.
- **HRV** reads segments separately. All five continuous datasets use a 0.5–8 Hz band for beat detection. Statistics use 0.5–5 Hz except on VitalDB. The compact `features --hrv` job uses the statistics detector's valleys. Use `hrv` for the original HRV workflow.
- **BP** is an independent branch for MIMIC-III and VitalDB. `bp` applies automatic multiscale peak detection (AMPD) directly to ABP. It uses the stored 100 Hz grid, including for VitalDB where an older script assumed 125 Hz. Flat traces return no beats. These estimates may differ from the filtered statistics job.
- **Selected rows** retain the statistic columns. Change `select` options and write another path to compare cohorts. Use `summary` on either statistics or selected rows to compare counts.
- **Pulses** stores representative beats, candidate valley indices, start offsets and recalculated BP medians. ABP peak detection here uses 0.5–8 Hz. Only the Ring-BP-Dynamic pulse selection path reverses PPG samples. Its offsets refer to that reversed signal.
- **Pulse features** reads persisted pulses, skips unsuccessful selections and writes 164 descriptors, the normalized waveform, VPG, APG, fiducial indices and median labels. Original pulse tables can omit `dataset` and `subject_id`. The dataset argument supplies the former. The latter stays null without a mapping.

To continue a partial extraction, add `--processed previous-output/` and choose a **new** destination for the remaining rows. The original scripts skipped complete files. A Spark left anti-join uses `dataset`, `subject_seg_id` and `window_id` so a partially processed recording can continue. Use only prior results from the same job and processing settings. Combine the two outputs before downstream analysis.

The default window is 30 seconds. Use `--window-seconds 5` or `--window-seconds 10` on both `segment` and the default `select` profile to explore shorter windows. Table 4 thresholds were defined for 30 seconds. Segmentation keeps partial tails yielding at least one output sample. PPG-BP uses one 2.1-second clip per recording. Pass its segments directly to `pulses`, skipping Table 4 and HRV.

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

## Two SNR conventions

The [paper](https://doi.org/10.34133/hds.0511) defines SNR in dB in Equation 4. The original statistics and bucket scripts calculate a linear power ratio. Several printed thresholds are close to the linear bin edges. The two comparisons can retain different cohorts. Record the profile when reporting results.

| `select` profile | SNR columns | Cutoffs and window rule |
|:--|:--|:--|
| `paper` (default) | `ppg_snr`, `abp_snr` | Apply the printed Table 4 numbers to Equation 4 dB. Require a full window. |
| `cluster` | `ppg_snr_linear`, `abp_snr_linear` | Follow the original SQL examples, including Queensland PPG 7.023, VitalDB PPG 1.652 and MIMIC-III ABP 9.903. No explicit window-length requirement. |

Both profiles check completeness, pressure ranges and the autocorrelation peak. The historical linear scores use the job-specific cutoff and original Welch bin boundaries. The dB calculation always uses 0.5–8 Hz. Converting the stored scores with a logarithm alone will not align the two formulas.

## Histograms and representative waveforms

```bash
python -m segmentdb.warehouse histogram vitaldb stats/ ac-hist/ --feature ppg_ypeak
python -m segmentdb.warehouse histogram vitaldb stats/ sbp-hist/ --feature sbp_median
python -m segmentdb.warehouse buckets vitaldb stats/ by-snr/ --feature ppg_snr_linear
python -m segmentdb.warehouse buckets vitaldb stats/ ac-review/ --feature ppg_ypeak --examples 1
python -m segmentdb.warehouse subjects vitaldb stats/ subject-bp/
```

The histogram job uses the study's RDD `histogram(50)` convention and returns the left edge (`bins`), right edge (`upper`) and frequency (`freq`). BP histograms apply each target's bounds independently. The bucket job uses Spark ML `Bucketizer` with the [original SNR boundaries](../segmentdb/snr_splits.json) for each channel or AC steps of 0.1. The full output keeps an invalid bucket. Example selection skips invalid rows and uses a repeatable ordering within each bucket. Bucketed rows contain waveform samples and must stay with the source data.

The `subjects` job preserves the original normal-range counts, extrema, means, sample SDs and spans. For DBP extrema it checks the upper bound against DBP, correcting a mixed-column comparison in one MIMIC script. `table3` combines these statistics with segment counts. It uses the cross-dataset job's joint BP range for pooled segment means and SDs, and each target's independent range for subject summaries.

## Select and analyze a cohort

The [Table 4 filters](../README.md#spark-pipeline) use SNR in dB and the autocorrelation peak (`*_ypeak`). The following example adds study-specific criteria to the SQL query. The numbers 2 and 5 are examples chosen for this command.

```bash
python -m segmentdb.warehouse select vitaldb stats/ variable-bp/ \
  --min-sbp-std 2 --where "pulse_pw > 0" --min-subject-sbp-std 5
```

1. `--min-sbp-std` limits the standard deviation of systolic readings **inside each window**. The optional `--where` argument accepts a Spark SQL predicate over feature columns.
2. `--min-subject-sbp-std` then uses the **sample standard deviation of window medians per subject**. At least two valid medians are required. A left semi-join keeps all surviving windows for the selected subjects.
3. For subject-level work check `subjects` in the summary first. A null value means there are no mapped subjects. Missing or blank subject IDs are excluded from subject selection and subject correlations.

The summary gives Table 3-style counts. Completeness checks for missing samples, BP availability requires both medians, and pulse detection requires at least two PPG valleys. A statistics-only table has no representative pulse and reports null for `pulse_extracted`. Count successes in the pulse layer separately from detection failures.

The correlation job uses available HRV columns by default. Supply `--features ppg_mean_hr ppg_rmssd` to narrow the analysis. The result contains `dataset`, `level`, `feature`, `target`, `n` and `pcc`. Undefined correlations are null.

| Level | Calculation | Meaning of `n` |
|:--|:--|:--|
| `segment` (Figure 7) | Compute one Pearson coefficient per feature and BP target, requiring both medians in range. | Valid window pairs |
| `subject` (Figure 6) | Filter each BP target independently, calculate a coefficient per subject, then average defined coefficients with equal subject weights. | Subjects with a defined coefficient |

Choose the input cohort explicitly. The cluster commands analyze the standalone HRV rows with the analysis filters. For an additional Table 4 restriction, join the selected keys to HRV by `dataset`, `subject_seg_id` and `window_id` using a left semi-join, as shown in the [notebook](../examples/analysis.ipynb).

## Inspect pulses and sampling-rate effects

```bash
python -m pip install ".[spark,plots]"
python examples/plot_pulse.py descriptors/ pulse.png --dataset vitaldb
python examples/downsampling.py ppg-bp-clips/ --csv agreement.csv --plot figure12.png
```

The pulse plot reads one representative beat, normalized PPG and the filtered derivatives. Source-compatible column names have a few historical quirks. `HR` denotes pulse width in samples. `A1_A2` and `A1_A3` use frequency ratios. `VPG_wy_area` returns the O–w area. Companion columns ending in `_corrected` give the corresponding amplitude ratios and w–y area. `PPG_N_direct` records the direct notch candidate separately from the original fallback. The plot omits an undetected direct notch. For Figure 10 and the 11 regressors, see the [model guide](models.md).

The [Figure 12 script](../examples/downsampling.py) starts from the original 1 kHz PPG-BP text clips. It compares timings from the filtered original and every tenth sample. It reports paired count, RMSE, bias and limits of agreement for peaks, valleys, widths and maximum-upstroke timing. Mismatched slope counts skip the affected clip's slope pairs so subsequent clips stay aligned.
