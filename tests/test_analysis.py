"""Synthetic examples for the two HRV–BP correlation analyses."""

import unittest
from importlib.util import find_spec


@unittest.skipUnless(find_spec("pyspark"), "requires the spark extra")
class CorrelationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from pyspark.sql import SparkSession

        cls.spark = (SparkSession.builder.master("local[2]").appName("SegmentDB correlations")
                     .config("spark.ui.enabled", "false")
                     .config("spark.sql.shuffle.partitions", 2)
                     .config("spark.sql.ansi.enabled", "true").getOrCreate())

    @classmethod
    def tearDownClass(cls):
        cls.spark.stop()

    def test_segments_use_joint_pressure_bounds_and_feature_specific_pairs(self):
        from segmentdb.analysis import correlations

        rows = self.spark.sql("""
            SELECT dataset, sbp_median, dbp_median, CAST(hr AS DOUBLE) AS ppg_mean_hr,
                   5 AS ppg_sdnn
            FROM VALUES
                ('bcg',       70,  40, '1'),
                ('bcg',      220, 140, '2'),
                ('bcg',      100, 141, '3'),
                ('bcg',       69,  60, '4'),
                ('bcg',      100,  60, '-99999'),
                ('bcg',      100,  60, 'NaN'),
                ('bcg',      100,  60, 'Infinity'),
                ('bcg',      100,  60, NULL),
                ('vitaldb',  110,  80, '3'),
                ('vitaldb',  105,  90, '4'),
                ('ppg-bp',   100,  80, '5')
            AS signals(dataset, sbp_median, dbp_median, hr)
        """)
        result = correlations(rows)
        self.assertEqual(result.columns, ["dataset", "level", "feature", "target", "n", "pcc"])
        stats = {(r.dataset, r.feature, r.target): r for r in result.collect()}
        self.assertEqual(len(stats), 8)
        self.assertTrue(all(r.level == "segment" for r in stats.values()))
        hr = stats["bcg", "ppg_mean_hr", "sbp_median"]
        self.assertEqual(hr.n, 2)
        self.assertAlmostEqual(hr.pcc, 1.0)
        constant = stats["bcg", "ppg_sdnn", "dbp_median"]
        self.assertEqual(constant.n, 6)
        self.assertIsNone(constant.pcc)
        self.assertAlmostEqual(stats["vitaldb", "ppg_mean_hr", "sbp_median"].pcc, -1)
        self.assertAlmostEqual(stats["vitaldb", "ppg_mean_hr", "dbp_median"].pcc, 1)

    def test_subjects_pool_recordings_and_get_equal_weight(self):
        from segmentdb.analysis import correlations

        rows = self.spark.sql("""
            SELECT 'mimic-iii' AS dataset, * FROM VALUES
                ('a', 'a1', 0,  1, 100,  60),
                ('a', 'a2', 0,  2, 110, 150),
                ('b', 'b1', 0,  1, 130,  60),
                ('b', 'b1', 1,  2, 120,  70),
                ('b', 'b1', 2,  3, 110,  80),
                ('b', 'b1', 3,  4, 100,  90),
                ('c', 'c1', 0,  2, 100,  90),
                ('c', 'c1', 1,  2, 110,  80),
                ('d', 'd1', 0,  3, 100,  70),
                (NULL,'e1', 0,  1, 110,  80),
                (NULL,'e1', 1,  2, 120,  70),
                ('  ','f1', 0,  1, 110,  80),
                ('  ','f1', 1,  2, 120,  70)
            AS signals(subject_id, subject_seg_id, window_id, ppg_sdnn, sbp_median, dbp_median)
        """)
        result = correlations(rows, level="subject", features=["ppg_sdnn"])
        stats = {r.target: r for r in result.collect()}
        self.assertEqual(stats["sbp_median"].n, 2)
        self.assertAlmostEqual(stats["sbp_median"].pcc, 0)
        self.assertEqual(stats["dbp_median"].n, 1)
        self.assertAlmostEqual(stats["dbp_median"].pcc, 1)
        with self.assertRaisesRegex(ValueError, "subject_id"):
            correlations(rows.drop("subject_id"), level="subject")
        with self.assertRaisesRegex(ValueError, "level"):
            correlations(rows, level="recording")
        with self.assertRaisesRegex(ValueError, "HRV"):
            correlations(rows.drop("ppg_sdnn"))
