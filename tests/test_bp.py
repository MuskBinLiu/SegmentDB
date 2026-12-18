"""Synthetic regression cases for the original ABP extraction jobs."""

import unittest
from importlib.util import find_spec

import numpy as np

from segmentdb.bp import ampd_peaks, describe_bp


class PressureTests(unittest.TestCase):
    def test_multiscale_extrema(self):
        abp = 100 + 20 * np.sin(2 * np.pi * np.arange(3000) / 100)
        for dataset in ("mimic-iii", "vitaldb"):
            with self.subTest(dataset=dataset):
                result = describe_bp(abp, dataset)
                self.assertEqual(result["sbp_idx"], "|".join(map(str, range(125, 3000, 100))))
                self.assertEqual(result["dbp_idx"], "|".join(map(str, range(75, 2975, 100))))
                self.assertEqual(result["sbp_nums"], 29)
                self.assertEqual(result["dbp_nums"], 29)
                self.assertAlmostEqual(result["sbp_median"], 120)
                self.assertAlmostEqual(result["dbp_median"], 80)
                self.assertAlmostEqual(result["sbp_std"], 0)
                self.assertGreater(result["abp_snr_linear"], 0)

    def test_first_scale_and_missing_data(self):
        np.testing.assert_array_equal(ampd_peaks([1, 2, 1]), [1])
        self.assertEqual(ampd_peaks([1, 1, 1, 1]).size, 0)
        flat = describe_bp(np.full(100, 85), "vitaldb")
        self.assertEqual(flat["sbp_nums"], 0)
        self.assertIsNone(flat["dbp_median"])
        self.assertIsNone(flat["abp_snr_linear"])
        missing = describe_bp([80, 100, np.nan, 90, 80], "mimic-iii")
        self.assertTrue(all(value is None for value in missing.values()))
        with self.assertRaisesRegex(ValueError, "AMPD"):
            describe_bp([80, 120, 90], "queensland")


@unittest.skipUnless(find_spec("pyspark"), "requires the spark extra")
class PressureSparkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from pyspark.sql import SparkSession

        cls.spark = (SparkSession.builder.master("local[2]").appName("SegmentDB BP")
                     .config("spark.ui.enabled", "false")
                     .config("spark.sql.shuffle.partitions", 2).getOrCreate())

    @classmethod
    def tearDownClass(cls):
        cls.spark.stop()

    def test_legacy_windows_and_partition_jobs(self):
        from segmentdb.bp import extract_bp
        from segmentdb.segmentation import from_legacy_segments

        ppg = np.sin(2 * np.pi * np.arange(500) / 100)
        frame = self.spark.createDataFrame(
            [("001", "wave", 3, "|".join(map(str, ppg)), 500,
              "|".join(map(str, 100 + 20 * ppg)), 500)],
            ["subject_id", "subject_seg_id", "window_id", "PPG_ws", "PPG_length",
             "ABP_ws", "ABP_length"],
        )
        for dataset in ("mimic-iii", "vitaldb"):
            segments = from_legacy_segments(frame, dataset)
            row = extract_bp(segments, dataset, partitions=2).first()
            self.assertEqual((row.subject_id, row.subject_seg_id, row.window_id), ("001", "wave", 3))
            self.assertEqual(row.ppg_length, 500)
            np.testing.assert_allclose(np.fromstring(row.ppg, sep="|"), ppg)
            self.assertAlmostEqual(row.sbp_mean, 120)
            self.assertAlmostEqual(row.dbp_min, 80)
            self.assertEqual("ppg_valley_num" in row, dataset == "mimic-iii")

    def test_separate_pressure_exports(self):
        from segmentdb.segmentation import from_legacy_segments

        frame = self.spark.createDataFrame(
            [("wave", 0, "-1|0", 2, "110|120", 2, "70|80", 2)],
            ["subject_seg_id", "window_id", "PPG_ws", "PPG_length", "SBP_ws",
             "SBP_length", "DBP_ws", "DBP_length"],
        )
        row = from_legacy_segments(frame, "queensland").first()
        self.assertIsNone(row.subject_id)
        self.assertEqual((row.ppg, row.sbp, row.dbp), ("-1|0", "110|120", "70|80"))
        with self.assertRaisesRegex(ValueError, "ABP_ws"):
            from_legacy_segments(frame, "vitaldb")
        with self.assertRaisesRegex(ValueError, "PPG-BP"):
            from_legacy_segments(frame, "ppg-bp")


if __name__ == "__main__":
    unittest.main()
