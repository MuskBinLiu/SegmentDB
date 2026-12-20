<div align="center">

# SegmentDB

### Cuffless blood pressure estimation across six datasets

**Traditional machine learning (TML)** · [11 regression models](segmentdb/modeling.py) · [Train](examples/train_vitaldb.py) · [Evaluate](examples/evaluate_tml.py) · [Check subsets](examples/check_tml_subsets.py)

[English guide](docs/tml-test-subsets.md) · [Chinese guide](docs/tml-test-subsets.zh-CN.md) · [Run the synthetic checks](#tml-code-and-test-subsets)

**[Rebuild PPG-BP locally](#rebuild-ppg-bp-locally)** · [Original split and selection rules](splits/ppg-bp-v5.json) · [Processing code](segmentdb/ppgbp.py)

**[Rebuild Ring-BP-Dynamic locally](#rebuild-ring-bp-dynamic-locally)** · [Saved split and beat choices](splits/ring-bp-dynamic-v1.json) · [Processing code](segmentdb/ring.py)

[Fresh-clone verification results](#fresh-clone-verification)

Obtain the source data separately. The repository includes the split and processing code for both datasets. Anyone with the matching Ring recordings can link the published positions and beat choices to those records. Keep source recordings and generated tables private. No clinical tables, archived predictions or model weights are included.

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-b31b1b?style=flat-square)](https://pmc-oa-opendata.s3.amazonaws.com/PMC13875008.1/PMC13875008.1.pdf) [![Journal Health Data Science](https://img.shields.io/badge/Journal-Health_Data_Science-1f6feb?style=flat-square)](https://doi.org/10.34133/hds.0511) [![Full text on PubMed Central](https://img.shields.io/badge/Full_text-PubMed_Central-087e78?style=flat-square)](https://pmc.ncbi.nlm.nih.gov/articles/PMC13875008/) [![Citation BibTeX](https://img.shields.io/badge/Citation-BibTeX-6741b3?style=flat-square)](#citation)

[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776ab?style=flat-square&logo=python&logoColor=white)](#installation) [![Apache Spark 3.5](https://img.shields.io/badge/Apache_Spark-3.5-e25a1c?style=flat-square&logo=apachespark&logoColor=white)](#spark-pipeline) [![NumPy](https://img.shields.io/badge/NumPy-013243?style=flat-square&logo=numpy&logoColor=white)](https://numpy.org/) [![SciPy](https://img.shields.io/badge/SciPy-8caae6?style=flat-square&logo=scipy&logoColor=black)](https://scipy.org/) [![Code MIT](https://img.shields.io/badge/Code-MIT-2ea44f?style=flat-square)](LICENSE)

<picture>
  <source media="(max-width: 680px)" srcset="./assets/segmentdb-mobile.svg">
  <img src="./assets/segmentdb.svg" width="100%" alt="SegmentDB processes six datasets at 100 Hz. Four-second PPG and arterial pressure excerpts from MIMIC-III and VitalDB appear alongside extracted feature groups and recommended PPG quality thresholds.">
</picture>

<sub>Recorded PPG and arterial pressure from <a href="https://physionet.org/content/mimic3wdb/1.0/39/3981728/">MIMIC-III</a> (Moody et al., <a href="https://opendatacommons.org/licenses/odbl/1-0/">ODbL 1.0</a>) and <a href="https://vitaldb.net/dataset/">VitalDB</a> (Lee et al., <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>). Each trace shows four seconds resampled to 100 Hz and scaled separately for display. <a href="#quickstart">Reproduce the waveforms</a> · <a href="#spark-pipeline">Table 4 thresholds</a></sub>

**[Paper](https://doi.org/10.34133/hds.0511)** · **[PySpark jobs](segmentdb/warehouse.py)** · **[Analysis notebook](examples/analysis.ipynb)** · **[Model evaluation](docs/models.md)** · **[Cluster guide](docs/pyspark.md)**

[Installation](#installation) · [TML code and test subsets](#tml-code-and-test-subsets) · [Quickstart](#quickstart) · [Datasets](#datasets) · [Spark pipeline](#spark-pipeline) · [Features](#features) · [Citation](#citation)

</div>

## Highlights

- The [study](https://doi.org/10.34133/hds.0511) combines **over 13 million segments** to test how well models trained on one dataset perform on another.
- Run **PySpark jobs** for segmentation, signal quality, BP and HRV. Inspect waveforms by SNR and autocorrelation bucket before selecting a cohort with Spark SQL.
- Extract **164 pulse descriptors** from representative beats and their derivatives. Train and evaluate [11 regression models](docs/models.md) across datasets using the study’s 31 predictors.

## Installation

Use Python 3.11 for the examples. The basic installation runs locally with NumPy and SciPy.

```bash
git clone https://github.com/MuskBinLiu/SegmentDB.git
cd SegmentDB
python -m pip install .
```

## Rebuild PPG-BP locally

Download **PPG-BP Database.zip** from [Liang et al. on Figshare, version 5](https://doi.org/10.6084/m9.figshare.5459299.v5). Select the [individual ZIP file](https://ndownloader.figshare.com/files/9441097) and leave it compressed. Run the following commands from the repository root with Python 3.11, replacing the path with your local copy.

```bash
python -m pip install -e ".[ppgbp]"
python -m examples.replay_ppgbp "/path/to/PPG-BP Database.zip"
```

The [offline builder](examples/replay_ppgbp.py) verifies the input and the reconstructed feature values. It writes both versions and a verification report under `cohorts/ppg-bp-test/`. No Spark, server access or model training is required.

| Output | Rows | What it contains |
| --- | ---: | --- |
| `historical-test.parquet` | 154 | Both feature batches for each of 77 windows from the 73 saved test groups |
| `deduplicated-test.parquet` | 77 | Only the later batch of the same windows |
| `replay.json` | | Input, split and output checksums, feature names and counts |

For the **complete external cohort** used in the paper, add `--scope paper`. This includes both saved partitions and writes 452 historical rows and 226 deduplicated rows to `cohorts/ppg-bp-paper/`. The paper reports scores for the full historical cohort. Rebuilding features alone does not reproduce the original predictions.

The split uses positions in the public dataset. Anyone with the source ZIP can link them to source records. Keep generated files local. See the [reconstruction notes](docs/tml-test-subsets.md#rebuild-ppg-bp-from-figshare) for selection rules, validation and scoring.

## Rebuild Ring-BP-Dynamic locally

You need **authorized access to the matching 100 Hz aligned recordings**. No public download for this input has been verified. Run the commands from the repository root. Keep the recordings outside the source tree.

```bash
python -m pip install -e ".[ring]"
python -m examples.replay_ring "/path/to/Ring-BP-Dynamic"
python -m examples.replay_ring "/path/to/Ring-BP-Dynamic" --scope paper
```

The [offline builder](examples/replay_ring.py) writes two Parquet tables and a verification report for each scope.

| Scope | Output directory | Groups | Historical rows | Later batch only |
| --- | --- | ---: | ---: | ---: |
| Saved test split (default) | `cohorts/ring-bp-dynamic-test/` | 10 | 348 | 174 |
| Complete external cohort (`--scope paper`) | `cohorts/ring-bp-dynamic-paper/` | 28 | 792 | 396 |

Each window contributes two different representative beats to the historical version. The deduplicated version keeps the later beat. See the [Ring input layout, filtering and beat selection](docs/tml-test-subsets.md#rebuild-ring-bp-dynamic) or [Chinese guide](docs/tml-test-subsets.zh-CN.md#ring-bp-dynamic-本地重建). Both commands stop at feature reconstruction.

## Fresh-clone verification

We cloned SegmentDB from GitHub at commit `c65770d`, installed the dependencies from this README in a fresh Python 3.11 environment, and ran both replay commands with the default test scope and with `--scope paper`. The inputs were the original PPG-BP v5 ZIP from Figshare and an authorized copy of the matching 100 Hz aligned Ring-BP-Dynamic recordings.

| Dataset | Scope | Record groups | Historical rows | Deduplicated rows |
| --- | --- | ---: | ---: | ---: |
| PPG-BP | Saved test split | 73 | 154 | 77 |
| PPG-BP | Full external cohort | 219 | 452 | 226 |
| Ring-BP-Dynamic | Saved test split | 10 | 348 | 174 |
| Ring-BP-Dynamic | Full external cohort | 28 | 792 | 396 |

All eight generated tables matched previously exported copies of the original feature archives from server 05. We compared group membership within each split, window counts, batch assignments, both reference blood pressures, and all 30 stored features, including missing values. Every deduplicated table matched the later batch of its historical table row for row.

The comparison accounts for the record and window keys that were reassigned in the archive exports. In the PPG-BP `train` partition, eight groups formed four pairs with identical contents and no feature values. We verified their split, contents, and multiplicities. Within each pair, the table values alone cannot identify which original group is which. [Tested commit](https://github.com/MuskBinLiu/SegmentDB/commit/c65770d948922d1ef2ae32a0c706b3f3cb909041) · [Chinese verification notes](docs/tml-test-subsets.zh-CN.md#从-github-重新克隆后的核验结果)

## TML code and test subsets

**[TML guide](docs/tml-test-subsets.md)** · [Chinese guide](docs/tml-test-subsets.zh-CN.md) · [Paper](https://doi.org/10.34133/hds.0511)

All 11 regressors, including Linear Regression, Lasso and CatBoost, share a training pipeline. For each regressor, the pipeline fits separate models for systolic and diastolic blood pressure.

| Source | Where to start |
| --- | --- |
| [Model implementation](segmentdb/modeling.py) | `pulse_predictors` builds 31 features. `split_subjects` selects VitalDB training subjects. `_regressor` selects a model and `fit_predict` fits both targets. |
| [Training command](examples/train_vitaldb.py) | Load one or more external cohorts and export predictions by dataset and feature batch. |
| [Evaluation command](examples/evaluate_tml.py) | Align predictions with labels by window, score each record group and average the scores. |
| [Subset checks](examples/check_tml_subsets.py) | Check file hashes and verify that the deduplicated rows match the later batch. |

Run these checks from the repository root with Python 3.11. They use synthetic data and require no clinical records, weights or Spark cluster.

```bash
python -m pip install -e ".[models,ppgbp]"
python -m unittest discover -s tests -p "test_replay_ppgbp.py"
python -m unittest discover -s tests -p "test_modeling.py"
python -m unittest discover -s tests -p "test_evaluate_tml.py"
python -m unittest discover -s tests -p "test_check_tml_subsets.py"
```

### Test data and evaluation

The counts below describe the original **test** partition. Both versions share the same windows and reference pressures. Use one version per analysis. Locally reconstructed tables for either dataset require fresh predictions with matching window and batch keys. The separate archive checks below apply only to users who have a complete, authorized archive with matching prediction files.

| Test subset | Record groups | Historical rows | Deduplicated rows |
| --- | ---: | ---: | ---: |
| PPG-BP | 73 | 154 | 77 |
| Ring-BP-Dynamic | 10 | 348 | 174 |

<details>
<summary>Commands for authorized archives with matching saved predictions</summary>

Place the test folders under `cohorts/`. From the repository root, check both versions and score the historical predictions without training a model.

```bash
python -m examples.check_tml_subsets --root cohorts
python -m examples.evaluate_tml cohorts/ppg-bp-test/historical-test.parquet cohorts/ppg-bp-test/archive-predictions.parquet --scope subset --output ppg-historical.csv
python -m examples.evaluate_tml cohorts/ring-bp-dynamic-test/historical-test.parquet cohorts/ring-bp-dynamic-test/archive-predictions.parquet --scope subset --output ring-historical.csv
```

For deduplicated evaluation, supply an authorized VitalDB feature table with saved assignments or [bring your own predictions](docs/tml-test-subsets.md). The example below fits a new model and requires a fresh output directory.

```bash
python -m examples.train_vitaldb cohorts/vitaldb.parquet runs/linear --tml --split original --model linear_regression --external cohorts/ppg-bp-test/deduplicated-test.parquet --external cohorts/ring-bp-dynamic-test/deduplicated-test.parquet
python -m examples.evaluate_tml cohorts/ppg-bp-test/deduplicated-test.parquet runs/linear/ppg-bp.parquet --scope subset --output ppg-deduplicated.csv
python -m examples.evaluate_tml cohorts/ring-bp-dynamic-test/deduplicated-test.parquet runs/linear/ring-bp-dynamic.parquet --scope subset --output ring-deduplicated.csv
```

</details>

The original test subset contains 46 PPG-BP windows with all 30 predictors missing. They are retained in both versions. The paper used **both** saved partitions of each external dataset. Use [the paper's Table 10](https://doi.org/10.34133/hds.0511) for published results and identify test-only scores as separate analyses.

## Quickstart

The [example](examples/real_signals.py) downloads two public recordings into memory, then processes one 30-second window from each. It pairs photoplethysmography (PPG) with arterial blood pressure (ABP) and reports median systolic and diastolic pressures from the ABP peaks and valleys.

```bash
python -m pip install "pyarrow>=14,<18" matplotlib
python examples/real_signals.py --plot
```

![Measured PPG and ABP from seconds 15 to 19 of the MIMIC-III and VitalDB windows. The pressure axes share a scale in mmHg.](assets/recordings.png)

The figure shows seconds 15–19 of each window. The medians below use all 30 seconds. Omit `--plot` to run on a server without a display.

```text
mimic-iii  SBP 123.6  DBP 45.5 mmHg
vitaldb  SBP 153.1  DBP 61.5 mmHg
```

<details>
<summary><b>Waveform sources, processing and licenses</b></summary>

| Source | Channels | Window relative to source | Processing |
|:--|:--|:--|:--|
| [MIMIC-III Waveform Database v1.0](https://physionet.org/content/mimic3wdb/1.0/39/3981728/) | `PLETH`, `ABP` | 20–50 s from the start of segment `3981728_0018` | Apply the [WFDB calibration](https://physionet.org/files/mimic3wdb/1.0/39/3981728/3981728_0018.hea), then resample from 125 to 100 Hz in SegmentDB. |
| [VitalDB Open Dataset](https://api.vitaldb.net/) | `SNUADC/PLETH`, `SNUADC/ART` | 3210–3240 s from the common start of the two tracks in case 1 | Apply each block's gain and bias, resample from 500 to 100 Hz with a polyphase filter and trim two seconds of padding on each side. |

Both figures preserve the recorded timing between channels. PPG amplitudes are in device-specific units. The two windows meet the Table 4 quality thresholds and serve as reproducible examples. Their inclusion in the study cohort has not been verified.

- MIMIC-III waveforms come from [Moody et al. (2020)](https://doi.org/10.13026/c2607m), available under the [Open Database License 1.0](https://opendatacommons.org/licenses/odbl/1-0/). Related references include [Johnson et al. (2016)](https://doi.org/10.1038/sdata.2016.35), the [parent database](https://doi.org/10.13026/C2XW26) and [PhysioNet](https://doi.org/10.1038/s44360-026-00096-z).
- VitalDB waveforms are adapted from [Lee et al. (2022)](https://doi.org/10.1038/s41597-022-01411-5) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

</details>

## Datasets

See the [TML guide](docs/tml-test-subsets.md) for the original test partitions and how they differ from the complete external evaluations in the paper.

The pipeline starts with aligned recordings. Supply the channels in the order shown below. Rates refer to the input after alignment. The repository includes waveform plots only. The example retrieves the underlying data from the original providers.

| Dataset | Argument | Input rate | Signal columns |
|:--|:--|--:|:--|
| MIMIC-III | `mimic-iii` | 125 Hz | `PPG`, `ABP` |
| VitalDB | `vitaldb` | 100 Hz | `SNUADC/PLETH`, `SNUADC/ART` |
| BCG | `bcg` | 1,000 Hz | `PPG`, `reBAP` |
| Ring-BP-Dynamic | `ring-bp-dynamic` | 100 Hz | `ppg_infrared`, `sbp`, `dbp` |
| Queensland | `queensland` | 100 Hz | `Pleth`, `SBP`, `DBP` |
| PPG-BP | `ppg-bp` | 1,000 Hz | `PPG`, `SBP`, `DBP` |

<details>
<summary><b>Preparing each dataset</b></summary>

Supply pressures in mmHg, except for the original BCG column.

- **MIMIC-III** — Align each PPG waveform with its ABP recording.
- **VitalDB** — Select the first available case per subject and export both channels at 100 Hz.
- **BCG** — Retain the original `reBAP` values. The pipeline multiplies them by 100.
- **Ring-BP-Dynamic** — Downsample the 200 Hz pressure channels before joining them to PPG.
- **Queensland** — Align the systolic (SBP) and diastolic (DBP) pressure series to the PPG samples.
- **PPG-BP** — Assign a separate key to each 2.1-second clip and repeat its cuff readings on each row.

</details>

## Spark pipeline

The [job runner](segmentdb/warehouse.py) implements the processing layers in [Figure 1](https://pmc.ncbi.nlm.nih.gov/articles/PMC13875008/#F1). Each job reads the preceding layer from storage and writes a new Parquet directory. See the [cluster guide](docs/pyspark.md) for input layouts, HDFS paths and YARN submission.

| Stage | PySpark implementation | Output |
|:--|:--|:--|
| [Ingest](segmentdb/ingest.py) | CSV readers, ordered windows and metadata joins | Aligned samples with recording and optional subject IDs |
| [Segment](segmentdb/segmentation.py) | `groupBy` and `applyInPandas` | Non-overlapping 100 Hz windows |
| [Statistics and HRV](segmentdb/spark_features.py) · [BP extraction](segmentdb/bp.py) | Separate `rdd.mapPartitions` jobs | Signal descriptors, 32 HRV fields and BP summaries |
| [Distributions](segmentdb/distributions.py) · [Selection](segmentdb/subsets.py) | RDD histograms, ML Bucketizer, Spark SQL and semi-joins | Tables 3–4, Figures 4–5 and A1–A2 |
| [Pulse wave analysis](segmentdb/pwa.py) | Store representative pulses, then run a second extraction job | PPG, VPG, APG, landmarks and pulse features for Figures 8–10 |
| [Correlations](segmentdb/analysis.py) · [Evaluation](segmentdb/evaluation.py) | Grouped moments, errors and cumulative percentages | Subject and segment results for Figures 6–7 and model comparisons |

**Try it on real signals.** Install the Spark and HRV extras with a compatible JVM and local Hadoop filesystem. The [local Spark example](examples/spark_real_signals.py) uses the same two public recordings as the quickstart. It writes the intermediate layers to a temporary directory, applies Table 4 and prints the retained windows.

```bash
python -m pip install ".[spark,hrv,plots]"
python examples/spark_real_signals.py --hrv
```

**Explore the results.** Add `--output demo` to keep the public example layers, then open the [analysis notebook](examples/analysis.ipynb). It includes SQL summaries, histogram and bucket inspection, subject variability, HRV correlations and a pulse feature correlation matrix. The two example windows demonstrate processing. The subject and model analyses require larger cohorts with subject IDs.

**Run individual jobs.** The default CSV layout requires a de-identified recording key (`subject_seg_id`), a consecutive zero-based integer sample number (`index`) and the [signal columns](#datasets). Use one recording key per uninterrupted recording. Include a separate `subject_id` for subject-level analysis.

```bash
python -m segmentdb.warehouse segment queensland recordings/ segments/
python -m segmentdb.warehouse stats queensland segments/ stats/
python -m segmentdb.warehouse hrv queensland segments/ hrv/
python -m segmentdb.warehouse table3 queensland stats/ summary/
python -m segmentdb.warehouse select queensland stats/ clean/
python -m segmentdb.warehouse pulses queensland clean/ pulses/
python -m segmentdb.warehouse pulse-features queensland pulses/ descriptors/
python -m segmentdb.warehouse correlate queensland hrv/ correlations/ --level segment
```

For a single pass, `python -m segmentdb.spark queensland recordings/ output/ --hrv --high-quality` keeps the original recording-level output schema.

<details>
<summary><b>Quality filters and thresholds from Table 4</b></summary>

By default, `select` and the single-pass `--high-quality` filter require complete windows with no missing samples, median SBP of 70–220 mmHg and median DBP of 40–140 mmHg. The default applies the printed Table 4 numbers using Equation 4 SNR in dB and the maximum autocorrelation (AC). Table 4 excludes PPG-BP. Use [`select --profile cluster`](docs/pyspark.md#two-snr-conventions) for the historical SQL thresholds on the linear power ratio.

| Dataset | PPG SNR (dB) | PPG AC | ABP SNR (dB) | ABP AC |
|:--|--:|--:|--:|--:|
| MIMIC-III | 11.34 | 0.7 | 9.90297 | 0.4 |
| VitalDB | 1.6532 | 0.6 | 27.5 | 0.5 |
| BCG | 2.955 | 0.2 | 3.059 | 0.2 |
| Ring-BP-Dynamic | 3.07 | 0.6 | — | — |
| Queensland | 7.923 | 0.6 | — | — |

</details>

## Features

| Module | Output |
|:--|:--|
| [Signal and pressure features](segmentdb/features.py) | Quality scores, peak and valley locations, BP summaries and PPG–ABP correlations |
| [Pulse features](segmentdb/pulse.py) | Pulse width, area, shape and frequency features |
| [Two-stage PWA](segmentdb/pwa.py) | Representative pulse, derivatives, 14 landmarks and the original 164 descriptor columns |
| [Heart rate variability](segmentdb/hrv.py) | Time and frequency domain measures from PPG valley intervals, enabled with `--hrv` |
| [Training and evaluation](docs/models.md) | Held-out VitalDB subjects, five external datasets, model-specific tuning and Spark metrics |
| [Sampling-rate analysis](examples/downsampling.py) | PPG-BP timing agreement and Bland–Altman plots for Figure 12 |

<details>
<summary><b>Inspect a real VitalDB pulse and its derivatives</b></summary>

![Representative VitalDB pulse, normalized PPG, first and second derivatives and detected fiducial points.](assets/pulse-vitaldb.png)

The example uses the [VitalDB case 1 recording](#quickstart) from Lee et al. under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The directly detected notch is missing in this pulse. The [plotter](examples/plot_pulse.py) leaves it unmarked.

```bash
python examples/plot_pulse.py demo/vitaldb/descriptors pulse.png --dataset vitaldb
```

</details>

<details>
<summary><b>Differences from the original cluster jobs</b></summary>

The public code shares transformations across the study’s dataset-specific jobs. The published thresholds and processing changes can yield different rows from the original jobs.

- The two selection profiles use different SNR scales. Both use `*_ypeak` for autocorrelation. The `*_ac` columns measure amplitude.
- Pulse selection uses a repeatable seed per recording and window. The short-clip path uses SciPy minima detection. The [pulse module](segmentdb/pulse.py) documents differences between the source formulas and Table 7.
- A missing sample invalidates its channel for the whole FFT-resampled window. Undefined features are null. The HRV library leaves `ppg_tinn` undefined.

</details>

Run `python -m unittest discover -s tests` to check the pipeline with synthetic signals.

## Citation

[**SegmentDB: Evolving the Noninvasive Cuffless Blood Pressure Estimation into the Big Data Era**](https://doi.org/10.34133/hds.0511)\
Bin Liu, Wenqi Shi, Jiarong Chen, Jingbo Qiu, Cheng Chen, and Guoxing Wang\
*Health Data Science*, Vol. 6, Article 0511 (2026).

If you use SegmentDB in your research, please cite the paper.

```bibtex
@article{liu2026segmentdb,
  author  = {Liu, Bin and Shi, Wenqi and Chen, Jiarong and Qiu, Jingbo and Chen, Cheng and Wang, Guoxing},
  title   = {{SegmentDB}: Evolving the Noninvasive Cuffless Blood Pressure Estimation into the Big Data Era},
  journal = {Health Data Science},
  year    = {2026},
  volume  = {6},
  pages   = {0511},
  doi     = {10.34133/hds.0511},
  url     = {https://doi.org/10.34133/hds.0511}
}
```

## License

The code is available under the [MIT License](LICENSE).
