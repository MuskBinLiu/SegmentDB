import unittest
from importlib.util import find_spec
from unittest.mock import patch

import numpy as np

from segmentdb.hrv import HRV_TYPES, describe_hrv


class HRVInputTests(unittest.TestCase):
    def test_missing_or_invalid_valleys(self):
        for values in (None, [], [10], [0, 80], [0, 1, 2], [0, 80, 80, 160],
                       [0, 80, 70, 160], [0, np.nan, 160], [-1, 80, 160]):
            with self.subTest(values=values):
                self.assertEqual(describe_hrv(values), dict.fromkeys(HRV_TYPES))

    def test_invalid_sampling_rate(self):
        for fs in (0, -1, np.nan, np.inf):
            with self.assertRaises(ValueError):
                describe_hrv([0, 80, 160], fs)

    def test_optional_dependency(self):
        with patch.dict("sys.modules", {"hrvanalysis": None}):
            self.assertEqual(describe_hrv([]), dict.fromkeys(HRV_TYPES))
            with self.assertRaisesRegex(ImportError, r"\[hrv\]"):
                describe_hrv([0, 80, 160])


@unittest.skipUnless(find_spec("hrvanalysis"), "requires the [hrv] extra")
class HRVFeatureTests(unittest.TestCase):
    def test_vitaldb_window_uses_detected_valleys(self):
        from segmentdb.preprocessing import process_window

        ppg = np.cos(2 * np.pi * np.arange(3000) / 100)
        row = process_window("vitaldb", ppg, 100 + 20 * ppg, hrv=True)
        indices = np.fromstring(row["ppg_valley_idxs"], dtype=int, sep="|")
        self.assertEqual({name: row[name] for name in HRV_TYPES}, describe_hrv(indices))
        self.assertAlmostEqual(row["ppg_mean_hr"], 60, delta=1)

    def test_all_feature_groups_and_sampling_rate(self):
        valleys = np.cumsum([0] + [100, 102, 98, 101, 99] * 6)
        out = describe_hrv(valleys)
        self.assertEqual(out, describe_hrv((valleys * 2).tolist(), fs=200))
        self.assertEqual(len(HRV_TYPES), 32)
        self.assertEqual(list(out), list(HRV_TYPES))
        for name, value in out.items():
            if name == "ppg_tinn":
                self.assertIsNone(value)
            else:
                self.assertIs(type(value), float, name)
                self.assertTrue(np.isfinite(value), name)
        self.assertEqual(out["ppg_mean_nni"], 1000)
        self.assertEqual(out["ppg_nni_20"], 12)
        self.assertAlmostEqual(out["ppg_rmssd"], np.sqrt(700))
        power = out["ppg_vlf"] + out["ppg_lf"] + out["ppg_hf"]
        self.assertAlmostEqual(out["ppg_total_power"], power)
        self.assertEqual(out["ppg_triangular_index"], 5)
        self.assertAlmostEqual(out["ppg_csi"], out["ppg_sd2"] / out["ppg_sd1"])
        self.assertAlmostEqual(out["ppg_Modified_csi"], 4 * out["ppg_sd2"] * out["ppg_csi"])
        self.assertAlmostEqual(out["ppg_sampen"], 0)

    def test_outlier_and_ectopic_correction(self):
        # The 100 and 2300 ms outliers and a 1500 ms ectopic interval
        # interpolate back to 1000 ms between their neighbors.
        out = describe_hrv(np.cumsum([0, 100, 10, 100, 150, 100, 230, 100]))
        self.assertEqual(out["ppg_mean_hr"], 60)
        self.assertEqual(out["ppg_sdnn"], 0)
        self.assertIsNone(out["ppg_lf_hf_ratio"])
        self.assertIsNone(out["ppg_cvi"])
        self.assertIsNone(out["ppg_sampen"])


if __name__ == "__main__":
    unittest.main()
