# SegmentDB

SegmentDB brings together photoplethysmography (PPG) and blood pressure recordings from six datasets. It uses Apache Spark to preprocess signals at scale and helps researchers evaluate how well cuffless blood pressure models generalize across datasets.

## Paper

[**SegmentDB: Evolving the Noninvasive Cuffless Blood Pressure Estimation into the Big Data Era**](https://doi.org/10.34133/hds.0511)\
Bin Liu, Wenqi Shi, Jiarong Chen, Jingbo Qiu, Cheng Chen, and Guoxing Wang\
*Health Data Science*, Vol. 6, Article 0511 (2026).

## Citation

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

## Preprocessing and feature extraction

This repository adapts the study's dataset-specific Spark jobs into a shared pipeline. It starts from aligned recordings and produces 100 Hz waveforms, signal quality measures, blood pressure summaries, representative pulse features and optional heart rate variability (HRV) features. It contains no recordings or patient identifiers.

### Try one window

Use Python 3.11 and run `python -m pip install .` from the repository root. This synthetic VitalDB example processes 30 seconds of PPG and arterial blood pressure (ABP).

```python
import numpy as np
from segmentdb.preprocessing import process_window

t = np.arange(3000) / 100
ppg = np.cos(2 * np.pi * t)
abp = 100 + 20 * ppg
row = process_window("vitaldb", ppg, abp)
print(row["sbp_median"], row["dbp_median"])  # 120.0 80.0
```

### Process recordings with Spark

Install the Spark and HRV extras on the driver and workers. Spark requires a compatible JVM and filesystem configuration. The example reads header CSV files and writes a new Parquet directory partitioned by recording.

```bash
python -m pip install ".[spark,hrv]"
python -m segmentdb.spark queensland recordings/ segments/ --hrv --high-quality
```

Each row needs a de-identified recording key (`subject_seg_id`), a consecutive zero-based integer sample number (`index`) and the signal columns below. Use a separate key for each uninterrupted recording. Rates describe the inputs **after** source-specific alignment. Supply pressures in mmHg except where indicated.

| Dataset argument | Input rate | Signal columns in order | Preparation |
| --- | ---: | --- | --- |
| `mimic-iii` | 125 Hz | `PPG`, `ABP` | Use aligned waveform pairs. |
| `vitaldb` | 100 Hz | `SNUADC/PLETH`, `SNUADC/ART` | Select the first available case per subject and export both channels at 100 Hz. |
| `bcg` | 1,000 Hz | `PPG`, `reBAP` | The job multiplies the original `reBAP` values by 100. |
| `queensland` | 100 Hz | `Pleth`, `SBP`, `DBP` | Align both pressure series to the PPG samples. |
| `ring-bp-dynamic` | 100 Hz | `ppg_infrared`, `sbp`, `dbp` | Downsample the 200 Hz pressure channels before joining them to PPG. |
| `ppg-bp` | 1,000 Hz | `PPG`, `SBP`, `DBP` | Use one key per 2.1-second clip and repeat its cuff readings on each row. |

The job groups samples into non-overlapping 30-second windows, keeping partial tails that yield at least one output sample. PPG-BP clips stay separate. Waveform columns contain pipe-separated samples. A missing sample invalidates the whole channel within an FFT-resampled window.

### Interpreting the output

- `--high-quality` requires a complete window, no missing signal samples, Table 4 quality thresholds, median SBP of 70–220 mmHg and median DBP of 40–140 mmHg. Table 4 excludes PPG-BP.
- The filter uses `*_snr` in dB from Equation 4 and `*_ypeak` for autocorrelation. The original jobs' linear ratios are available as `*_snr_linear`. The separate `*_ac` columns measure amplitude.
- Pulse selection uses a repeatable seed per recording and window. The short-clip path uses SciPy minima detection. [Pulse feature definitions](segmentdb/pulse.py) describe differences between the source formulas and Table 7.
- Undefined features are null. The optional HRV library leaves `ppg_tinn` undefined. The shared pipeline and published quality thresholds can yield different rows from the original cluster jobs.

Run `python -m unittest discover -s tests` to check the pipeline with synthetic signals.
