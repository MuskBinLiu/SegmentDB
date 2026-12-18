"""Run with the spark extra and a local JVM. All samples are synthetic."""

import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory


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

    def test_conflicting_subjects_at_window_boundary(self):
        from segmentdb.segmentation import segment_recordings

        samples = self.spark.range(200).selectExpr(
            "'one' AS subject_seg_id", "IF(id < 100, 'p1', 'p2') AS subject_id",
            "id AS index", "1 AS Pleth", "120 AS SBP", "80 AS DBP",
        )
        windows = segment_recordings(samples, "queensland", window_seconds=1)
        with self.assertRaisesRegex(Exception, "Conflicting subject IDs across windows"):
            windows.collect()

    def test_independent_parquet_jobs(self):
        from segmentdb.warehouse import parse_args, run

        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()

            def path(name):
                return (root / name).as_uri()

            def job(stage, source, destination, *options):
                args = parse_args([stage, "queensland", path(source), path(destination), *options])
                run(self.spark, args)

            self.spark.range(9000).selectExpr(
                "'0001' AS subject_seg_id", "' 003 ' AS subject_id", "id AS index",
                "cos(2 * pi() * id / 100) AS Pleth",
                "100 + 10 * (id DIV 3000) AS SBP", "80 AS DBP",
            ).write.csv(path("samples"), header=True)
            job("segment", "samples", "segments")
            segments = self.spark.read.parquet(path("segments"))
            self.assertNotIn("sbp_median", segments.columns)
            self.assertEqual(segments.count(), 3)
            job("features", "segments", "features", "--partitions", "2")
            # A completed recording may still be missing individual windows.
            segments.where("window_id != 1").write.parquet(path("prior"))
            job("stats", "segments", "delta", "--processed", path("prior"))
            delta = self.spark.read.parquet(path("delta"))
            self.assertNotIn("pulse_pw", delta.columns)
            self.assertEqual([(r.window_id, r.sbp_median) for r in delta.collect()], [(1, 110)])
            job("select", "features", "selected", "--where", "sbp_median >= 110",
                "--min-subject-sbp-std", "5")
            clean = self.spark.read.parquet(path("selected")).orderBy("window_id")
            self.assertEqual(
                [(r.subject_id, r.subject_seg_id, r.window_id, r.sbp_median) for r in clean.collect()],
                [("003", "0001", 1, 110), ("003", "0001", 2, 120)],
            )
            job("summary", "features", "report")
            report = self.spark.read.parquet(path("report")).first()
            self.assertEqual((report.segments, report.recordings, report.subjects), (3, 1, 1))
            job("correlate", "selected", "analysis", "--features", "sbp_mean", "--level", "subject")
            results = self.spark.read.parquet(path("analysis")).collect()
            sbp = next(r for r in results if r.target == "sbp_median")
            self.assertEqual(sbp.n, 1)
            self.assertAlmostEqual(sbp.pcc, 1.0)
            job("select", "features", "empty", "--where", "sbp_median > 180")
            empty = self.spark.read.parquet(path("empty"))
            self.assertEqual(set(empty.columns), set(clean.columns))
            self.assertEqual(empty.count(), 0)
