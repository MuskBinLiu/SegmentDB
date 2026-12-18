"""Feature-layer checks using synthetic waveforms only."""

import unittest

import numpy as np
from scipy import signal

from segmentdb.features import FEATURE_TYPES, describe_segment


class SegmentFeaturesTest(unittest.TestCase):
    def setUp(self):
        self.time = np.arange(3000) / 100
        self.ppg = np.sin(2 * np.pi * self.time)
        self.abp = 100 + 20 * self.ppg

    def test_waveforms_and_schema(self):
        row = describe_segment(self.ppg, self.abp)
        self.assertEqual(list(row), list(FEATURE_TYPES))
        for name, dtype in FEATURE_TYPES.items():
            self.assertIs(type(row[name]), dtype, name)
        for kind in ("peak", "valley"):
            indices = row[f"ppg_{kind}_idxs"].split("|")
            self.assertEqual(row[f"ppg_{kind}_num"], len(indices))
            self.assertEqual(len(indices), 30)
        self.assertEqual(row["ppg_pulse_width_median"], 100)
        self.assertAlmostEqual(row["ppg_raw_amp_range"], 2)
        self.assertAlmostEqual(row["ppg_raw_amp_std"], self.ppg.std())
        self.assertAlmostEqual(row["sbp_median"], 120)
        self.assertAlmostEqual(row["dbp_median"], 80)
        self.assertEqual(row["sbp_nums"], 30)
        self.assertEqual(row["dbp_nums"], 30)
        self.assertAlmostEqual(row["corr_ppg_abp_raw"], 1)
        self.assertAlmostEqual(row["corr_ppg_abp_filter"], 1)

    def test_welch_snr_and_autocorrelation(self):
        wave = self.ppg + 0.25 * np.sin(2 * np.pi * 12 * self.time)
        freq, psd = signal.welch(
            wave, fs=100, window="hann", nperseg=256, noverlap=128, nfft=4096
        )
        band = (freq >= 0.5) & (freq <= 8)
        expected = 10 * np.log10(psd[band].sum() / psd[~band].sum())
        for cutoff in (5, 8):
            row = describe_segment(wave, high_hz=cutoff)
            self.assertAlmostEqual(row["ppg_snr"], expected)
            lo = np.flatnonzero(freq >= 0.5)[0]
            hi = np.flatnonzero(freq >= cutoff)[0]
            ratio = psd[lo+1:hi+1].sum() / (psd[:lo+1].sum() + psd[hi+1:-1].sum())
            self.assertAlmostEqual(row["ppg_snr_linear"], ratio)
            self.assertEqual(row["ppg_avgperiods"], 100)
            self.assertTrue(0.9 < row["ppg_ypeak"] < 1)
            self.assertEqual(row["ppg_ac"], 2)

    def test_separate_bp_readings(self):
        row = describe_segment(self.ppg, sbp=[120, np.nan, 114], dbp=[80, 75, 77])
        self.assertEqual(row["sbp_nums"], 3)
        self.assertAlmostEqual(row["sbp_empty_ratio"], 1 / 3)
        self.assertEqual(row["sbp_median"], 117)
        self.assertEqual(row["dbp_median"], 77)
        self.assertIsNone(row["abp_snr"])
        self.assertIsNone(row["corr_ppg_abp_raw"])

    def test_gaps_and_flat_signals(self):
        self.ppg[0] = np.nan
        row = describe_segment(self.ppg, self.abp)
        self.assertAlmostEqual(row["ppg_empty_ratio"], 1 / 3000)
        self.assertIsNone(row["ppg_snr"])
        self.assertIsNone(row["corr_ppg_abp_filter"])
        self.assertAlmostEqual(row["sbp_median"], 120)
        for wave in ([], [np.nan] * 100, [0] * 100):
            row = describe_segment(wave)
            self.assertIsNone(row["ppg_ypeak"])
            self.assertIsNone(row["ppg_snr"])

    def test_input_contract(self):
        with self.assertRaises(ValueError):
            describe_segment(self.ppg, self.abp[:-1])
        with self.assertRaises(ValueError):
            describe_segment(self.ppg, self.abp, sbp=[120])
        with self.assertRaises(ValueError):
            describe_segment(self.ppg[:, None])
        with self.assertRaises(ValueError):
            describe_segment(self.ppg, fs=16)
