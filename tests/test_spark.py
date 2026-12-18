"""Run with the spark extra and a local JVM. All samples are synthetic."""

import unittest
from importlib.util import find_spec


@unittest.skipUnless(find_spec("pyspark"), "requires the spark extra")
class SparkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from pyspark.sql import SparkSession

        cls.spark = (SparkSession.builder.master("local[2]").appName("SegmentDB test")
                     .config("spark.ui.enabled", "false")
                     .config("spark.sql.shuffle.partitions", 2).getOrCreate())

    @classmethod
    def tearDownClass(cls):
        cls.spark.stop()

    def test_recording_and_window_boundaries(self):
        from segmentdb.spark import build_segments, high_quality

        frame = self.spark.range(6005).selectExpr(
            "IF(id < 3005, 'a', 'b') AS subject_seg_id",
            "IF(id < 3005, id, id - 3005) AS index",
            "cos(2 * pi() * id / 100) AS Pleth",
            "IF(id < 3005, 120, 125) AS SBP", "80 AS DBP",
        ).orderBy("index", ascending=False)
        rows = build_segments(frame, "queensland").cache()
        try:
            result = rows.orderBy("subject_seg_id", "window_id").collect()
            self.assertEqual(
                [(r.subject_seg_id, r.window_id, r.ppg_length, r.sbp_median) for r in result],
                [("a", 0, 3000, 120), ("a", 1, 5, 120), ("b", 0, 3000, 125)],
            )
            self.assertEqual(result[0].ppg.split("|")[0], "1.0")
            self.assertEqual(high_quality(rows, "queensland").count(), 2)
        finally:
            rows.unpersist()

    def test_table_4_abp_thresholds(self):
        from segmentdb.spark import high_quality

        frame = self.spark.createDataFrame(
            [(3000, 0, 1.6532, 0.6, 0, 27.5, ac, 100, 60) for ac in [0.49, 0.5]],
            "ppg_length ppg_empty_ratio ppg_snr ppg_ypeak abp_empty_ratio "
            "abp_snr abp_ypeak sbp_median dbp_median".split(),
        )
        self.assertEqual(high_quality(frame, "vitaldb").count(), 1)
        with self.assertRaises(ValueError):
            high_quality(frame, "ppg-bp")
