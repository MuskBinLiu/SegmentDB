"""Spark SQL cohort tests with generated feature rows."""

import unittest
from importlib.util import find_spec


@unittest.skipUnless(find_spec("pyspark"), "requires the spark extra")
class SubsetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from pyspark.sql import SparkSession

        cls.spark = (SparkSession.builder.master("local[2]").appName("SegmentDB subsets")
                     .config("spark.ui.enabled", "false")
                     .config("spark.sql.shuffle.partitions", 2).getOrCreate())

    @classmethod
    def tearDownClass(cls):
        cls.spark.stop()

    def test_segment_thresholds(self):
        from segmentdb.subsets import high_quality

        frame = self.spark.sql("""
            SELECT *, 0 AS ppg_empty_ratio, 0 AS abp_empty_ratio,
                   0.7 AS ppg_ypeak, 9.90297 AS abp_snr
            FROM VALUES
              (1, 3000, 11.34D, 0.4D,  70, 140,  4D),
              (2, 3000, 11.34D, 0.4D, 220,  40,  3D),
              (3, 3000, 11.34D, 0.4D, 221,  40,  5D),
              (4, 1000, 11.34D, 0.4D, 120,  80,  4D),
              (5, 3000, double('NaN'), 0.4D, 120, 80, 4D),
              (6, 3000, 11.34D, double('Infinity'), 120, 80, 4D)
            AS v(id, ppg_length, ppg_snr, abp_ypeak, sbp_median, dbp_median, sbp_std)
        """)
        self.assertEqual(high_quality(frame, "mimic-iii").count(), 2)
        rows = high_quality(frame, "mimic-iii", min_sbp_std=4)
        self.assertEqual([r.id for r in rows.collect()], [1])
        self.assertEqual(high_quality(frame, "mimic-iii", window_seconds=10).first().id, 4)
        with self.assertRaises(ValueError):
            high_quality(frame, "mimic-iii", min_sbp_std=float("nan"))
        with self.assertRaises(ValueError):
            high_quality(frame, "mimic-iii", window_seconds=31)

    def test_subject_sd_uses_mapped_subject_and_single_dataset(self):
        from segmentdb.subsets import subject_cohort

        frame = self.spark.sql("""
            SELECT * FROM VALUES
              ('bcg',     'a', 'one',   100D),
              ('bcg',     'b', 'one',   120D),
              ('bcg',     'c', 'two',   120D),
              ('bcg',     'c', 'two',   121D),
              ('bcg',     'd', 'three', 110D),
              ('vitaldb', 'd', 'three', 180D),
              ('bcg',     'e', NULL,    100D),
              ('bcg',     'f', NULL,    180D)
            AS v(dataset, subject_seg_id, subject_id, sbp_median)
        """)
        cohort = subject_cohort(frame, "bcg", min_sbp_std=12)
        self.assertEqual(cohort.columns, frame.columns)
        self.assertEqual(sorted(r.subject_seg_id for r in cohort.collect()), ["a", "b"])
        with self.assertRaises(ValueError):
            subject_cohort(frame.drop("subject_id"), "bcg", min_sbp_std=0)

    def test_quality_report(self):
        from segmentdb.subsets import quality_report
        from pyspark.sql import functions as F

        frame = self.spark.sql("""
            SELECT * FROM VALUES
              ('a', 'one', 0, 0, 0, 120,  80, 20, 90),
              ('b', 'one', 0, 0, 1, 130, NULL, 1, NULL),
              ('b', 'one', 1, 0, 0, 240,  80,  2, NULL)
            AS v(subject_seg_id, subject_id, ppg_empty_ratio, sbp_empty_ratio,
                 dbp_empty_ratio, sbp_median, dbp_median, ppg_valley_num, pulse_pw)
        """)
        report = quality_report(frame, "queensland").first()
        self.assertEqual(report.asDict(), {
            "dataset": "queensland", "segments": 3, "recordings": 2, "subjects": 1,
            "complete_segments": 1, "complete_ppg": 2, "complete_bp": 2,
            "sbp_in_range": 2, "dbp_in_range": 2, "bp_available": 2,
            "pulse_detected": 2, "pulse_extracted": 1,
        })
        for unmapped in (frame.drop("subject_id"), frame.withColumn("subject_id", F.lit(None))):
            self.assertIsNone(quality_report(unmapped, "queensland").first().subjects)
