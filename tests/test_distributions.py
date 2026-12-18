"""Small Spark fixtures for the paper's dataset and waveform review jobs."""

import unittest
from importlib.util import find_spec


@unittest.skipUnless(find_spec("pyspark"), "requires the spark extra")
class DistributionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from pyspark.sql import SparkSession

        cls.spark = (SparkSession.builder.master("local[2]").appName("Distributions")
                     .config("spark.ui.enabled", "false")
                     .config("spark.sql.shuffle.partitions", 2).getOrCreate())
        cls.rows = cls.spark.sql("""
            SELECT *, 'mimic-iii' AS dataset, 0 AS ppg_empty_ratio, 0 AS abp_empty_ratio,
                   3000 AS ppg_length, 12D AS ppg_snr, 10D AS abp_snr,
                   11.34D AS ppg_snr_linear, 9.90298D AS abp_snr_linear,
                   0.5D AS abp_ypeak, 16 AS ppg_valley_num
            FROM VALUES
              ('p1', '01', 0, 0.7D, 100D, 70D),
              ('p1', '02', 0, 0.74D, 120D, 90D),
              ('p2', '03', 0, 0.9D, 180D, 100D),
              ('p2', '03', 1, 0.89D, 240D, 141D),
              (NULL, '04', 0, NULL, NULL, 80D)
            AS f(subject_id, subject_seg_id, window_id, ppg_ypeak, sbp_median, dbp_median)
        """)

    @classmethod
    def tearDownClass(cls):
        cls.spark.stop()

    def test_original_thresholds_are_distinct(self):
        from segmentdb.subsets import high_quality

        self.assertEqual(high_quality(self.rows, "mimic-iii").count(), 3)
        self.assertEqual(high_quality(self.rows, "mimic-iii", profile="cluster").count(), 0)
        from pyspark.sql import functions as F
        linear = self.rows.withColumn("abp_snr_linear", F.lit(9.903))
        self.assertEqual(high_quality(linear, "mimic-iii", profile="cluster").count(), 3)

    def test_bucket_boundaries_and_review_sample(self):
        from segmentdb.distributions import bucket_segments, bucket_splits, representative_segments

        self.assertAlmostEqual(bucket_splits("mimic-iii", "ppg_snr_linear")[2], 11.34065, places=4)
        self.assertAlmostEqual(bucket_splits("vitaldb", "abp_snr_linear")[2], 27.49553, places=4)
        with self.assertRaises(ValueError):
            bucket_splits("bcg", "ppg_snr")
        groups = bucket_segments(self.rows, "mimic-iii")
        self.assertEqual(sorted(r.ppg_ypeak_buckets for r in groups.collect()), [8, 8, 9, 10, 12])
        review = representative_segments(groups)
        self.assertEqual(sorted(r.ppg_ypeak_buckets for r in review.collect()), [8, 9, 10])

    def test_histogram_excludes_missing_and_out_of_range(self):
        from segmentdb.distributions import histogram

        hist = histogram(self.rows, "mimic-iii", "sbp_median", bins=2).orderBy("bins").collect()
        self.assertEqual([(h.bins, h.upper, h.freq) for h in hist], [(100, 140, 2), (140, 180, 1)])
        empty = histogram(self.rows.limit(0), "mimic-iii", "ppg_ypeak")
        self.assertEqual(empty.count(), 0)

    def test_subject_and_segment_counts_have_distinct_denominators(self):
        from segmentdb.distributions import subject_statistics, table3

        people = subject_statistics(self.rows, "mimic-iii").orderBy("subject_id").collect()
        self.assertEqual(len(people), 2)
        self.assertEqual(people[0].normal_sbp_delta, 20)
        self.assertEqual(people[1].max_normal_dbp, 100)
        self.assertIsNone(people[1].normal_sbp_std)
        summary = table3(self.rows, "mimic-iii").first()
        self.assertEqual(summary.mean_segments_per_subject, 2)
        self.assertEqual(summary.subject_sbp_mean_mean, 145)
        self.assertAlmostEqual(summary.segment_sbp_mean, 400 / 3)
        self.assertIsNone(summary.pulse_extracted)
        self.assertEqual(summary.failed_bp, 1)
