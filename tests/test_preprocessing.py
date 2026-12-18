import unittest

import numpy as np

from segmentdb.preprocessing import SOURCES, prepare_window, process_window


class WindowTests(unittest.TestCase):
    def test_six_sources(self):
        for dataset, source in SOURCES.items():
            with self.subTest(dataset=dataset):
                ppg = np.cos(2 * np.pi * np.arange(source.samples) / source.fs)
                if len(source.columns) == 2:
                    bp = [(100 + 20 * ppg) / (100 if dataset == "bcg" else 1)]
                elif dataset == "ppg-bp":
                    bp = [[120], [80]]
                else:
                    bp = [np.full(ppg.size, 120), np.full(ppg.size, 80)]
                row = process_window(dataset, ppg, *bp)
                length = 210 if dataset == "ppg-bp" else 3000
                self.assertEqual(row["ppg_length"], length)
                self.assertEqual(len(row["ppg"].split("|")), length)
                self.assertAlmostEqual(row["sbp_median"], 120, delta=0.5)
                self.assertAlmostEqual(row["dbp_median"], 80, delta=0.5)

    def test_missing_waveform_is_not_imputed(self):
        ppg = np.ones(3750)
        ppg[100] = np.nan
        row = process_window("mimic-iii", ppg, np.ones(3750))
        self.assertIsNone(row["ppg_snr"])
        self.assertEqual(row["ppg_empty_ratio"], 1)

    def test_short_tail(self):
        window = prepare_window("mimic-iii", np.arange(125), np.ones(125))
        self.assertEqual(len(window["ppg"]), 100)
        np.testing.assert_allclose(window["abp"], 1)

    def test_misaligned_waveforms_and_conflicting_labels(self):
        with self.assertRaises(ValueError):
            prepare_window("ring-bp-dynamic", np.ones(100), np.ones(200), np.ones(200))
        with self.assertRaises(ValueError):
            prepare_window("ppg-bp", np.ones(2100), [120, 130], [80])
        with self.assertRaises(ValueError):
            prepare_window("vitaldb", np.ones(3001), np.ones(3001))
