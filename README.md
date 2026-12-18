<div align="center">

# SegmentDB

### Cuffless blood pressure estimation across six datasets

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-b31b1b?style=flat-square)](https://pmc-oa-opendata.s3.amazonaws.com/PMC13875008.1/PMC13875008.1.pdf) [![Journal Health Data Science](https://img.shields.io/badge/Journal-Health_Data_Science-1f6feb?style=flat-square)](https://doi.org/10.34133/hds.0511) [![Full text on PubMed Central](https://img.shields.io/badge/Full_text-PubMed_Central-087e78?style=flat-square)](https://pmc.ncbi.nlm.nih.gov/articles/PMC13875008/) [![Citation BibTeX](https://img.shields.io/badge/Citation-BibTeX-6741b3?style=flat-square)](#citation)

[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776ab?style=flat-square&logo=python&logoColor=white)](#installation) [![Apache Spark 3.5](https://img.shields.io/badge/Apache_Spark-3.5-e25a1c?style=flat-square&logo=apachespark&logoColor=white)](#spark-pipeline) [![NumPy](https://img.shields.io/badge/NumPy-013243?style=flat-square&logo=numpy&logoColor=white)](https://numpy.org/) [![SciPy](https://img.shields.io/badge/SciPy-8caae6?style=flat-square&logo=scipy&logoColor=black)](https://scipy.org/) [![Code MIT](https://img.shields.io/badge/Code-MIT-2ea44f?style=flat-square)](LICENSE)

<picture>
  <source media="(max-width: 680px)" srcset="./assets/segmentdb-mobile.svg">
  <img src="./assets/segmentdb.svg" width="100%" alt="Six datasets supply PPG and blood pressure signals. SegmentDB processes windows at 100 Hz, extracts signal and pulse features, and applies dataset-specific quality thresholds from Table 4.">
</picture>

<sub>SegmentDB pairs photoplethysmography (PPG) with blood pressure measurements in 30-second windows, except for the 2.1-second PPG-BP clips. The waveforms are illustrative. The chart shows the minimum PPG signal-to-noise ratios from <a href="#spark-pipeline">Table 4</a>.</sub>

**[Paper](https://doi.org/10.34133/hds.0511)** · **[Full text](https://pmc.ncbi.nlm.nih.gov/articles/PMC13875008/)** · **[Source code](segmentdb/)**

[Installation](#installation) · [Quickstart](#quickstart) · [Datasets](#datasets) · [Spark pipeline](#spark-pipeline) · [Features](#features) · [Citation](#citation)

</div>

## Highlights

- The [study](https://doi.org/10.34133/hds.0511) combines **over 13 million segments** to test how well models trained on one dataset perform on another.
- Extract signal quality, pulse shape, blood pressure and optional heart rate variability (HRV) features from **100 Hz waveforms**.
- Use **Spark SQL** to select segments by signal quality and blood pressure range, then query the resulting Parquet files.

## Installation

Use Python 3.11 for the examples. The basic installation runs locally with NumPy and SciPy.

```bash
git clone https://github.com/MuskBinLiu/SegmentDB.git
cd SegmentDB
python -m pip install .
```

## Quickstart

Process one synthetic 30-second window in VitalDB format. The example estimates median systolic and diastolic pressures from the peaks and valleys of the arterial blood pressure (ABP) waveform.

```python
import numpy as np
from segmentdb.preprocessing import process_window

t = np.arange(3000) / 100
ppg = np.cos(2 * np.pi * t)
abp = 100 + 20 * ppg
row = process_window("vitaldb", ppg, abp)
print(row["sbp_median"], row["dbp_median"])  # 120.0 80.0
```

## Datasets

The pipeline starts with aligned recordings. Supply the channels in the order shown below. Rates refer to the input after alignment. The repository contains no recordings or patient identifiers.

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

Install the Spark and HRV extras on the driver and workers. Spark requires a compatible JVM and filesystem configuration.

```bash
python -m pip install ".[spark,hrv]"
python -m segmentdb.spark queensland recordings/ segments/ --hrv --high-quality
```

The job reads CSV files with headers. Each sample needs a de-identified recording key (`subject_seg_id`), a consecutive zero-based integer sample number (`index`) and the [signal columns](#datasets). Use a separate key for each uninterrupted recording.

Output goes to a new Parquet directory partitioned by recording. Each row represents a non-overlapping window, with pipe-separated waveform samples. By default the job keeps partial tails that yield at least one output sample.

<details>
<summary><b>Quality filters and thresholds from Table 4</b></summary>

`--high-quality` selects complete windows with no missing samples, median SBP of 70–220 mmHg and median DBP of 40–140 mmHg. Each signal must meet its minimum signal-to-noise ratio (SNR) and autocorrelation (AC). Table 4 excludes PPG-BP.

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
| [Heart rate variability](segmentdb/hrv.py) | Time and frequency domain measures from PPG valley intervals, enabled with `--hrv` |

<details>
<summary><b>Differences from the original cluster jobs</b></summary>

This implementation combines the study’s dataset-specific jobs. The published thresholds and processing changes can yield different rows from the original jobs.

- The filter uses `*_snr` in dB from Equation 4 and `*_ypeak` for autocorrelation. The original linear ratios are available as `*_snr_linear`. The `*_ac` columns measure amplitude.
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
