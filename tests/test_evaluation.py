"""PySpark checks for synthetic prediction pairs with known errors."""

import math
import unittest
from importlib.util import find_spec


@unittest.skipUnless(find_spec("pyspark"), "requires the spark extra")
class EvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from pyspark.sql import SparkSession

        cls.spark = (SparkSession.builder.master("local[2]").appName("SegmentDB evaluation")
                     .config("spark.ui.enabled", "false")
                     .config("spark.sql.shuffle.partitions", 2)
                     .config("spark.sql.ansi.enabled", "true").getOrCreate())

    @classmethod
    def tearDownClass(cls):
        cls.spark.stop()

    def test_error_sign_sample_sd_and_inclusive_cutoffs(self):
        from segmentdb.evaluation import evaluate_predictions

        frame = self.spark.sql("""
            SELECT 'bcg' AS dataset, 'model1' AS model, 'sbp' AS target, *
            FROM VALUES (100, 95D), (110, 120D), (120, 135D), (130, 110D),
                        (100, double('NaN')), (100, double('Infinity')),
                        (100, -99999D), (NULL, 130D)
            AS pairs(label, prediction)
        """)
        result = evaluate_predictions(frame).first()
        self.assertEqual(result.n, 4)
        self.assertEqual(result.me, 0)
        self.assertEqual(result.mae, 12.5)
        self.assertAlmostEqual(result.sde, math.sqrt(750 / 3))
        self.assertAlmostEqual(result.std, math.sqrt(750 / 4))
        self.assertAlmostEqual(result.rmse, math.sqrt(750 / 4))
        self.assertAlmostEqual(result.r, 300 / math.sqrt(500 * 850))
        self.assertEqual((result.cpe5, result.cpe10, result.cpe15), (25, 50, 75))
        self.assertEqual(result.bhs_grade, "D")
        with self.assertRaisesRegex(ValueError, "subject_id"):
            evaluate_predictions(frame, level="subject")
        with self.assertRaisesRegex(ValueError, "level"):
            evaluate_predictions(frame, level="window")

    def test_bhs_grade_requires_all_three_cutoffs(self):
        from segmentdb.evaluation import evaluate_predictions

        frame = self.spark.sql("""
            SELECT 'vitaldb' AS dataset, model, 'sbp' AS target, 210 AS label,
                   210 + CASE WHEN id < a THEN 5 WHEN id < b THEN 10
                              WHEN id < c THEN 15 ELSE 16 END AS prediction
            FROM range(20)
            CROSS JOIN VALUES ('m1', 12, 17, 19), ('m2', 10, 15, 18),
                              ('m3', 8, 13, 17), ('m4', 12, 16, 16)
            AS groups(model, a, b, c)
        """)
        grades = {r.model: r.bhs_grade for r in evaluate_predictions(frame).collect()}
        self.assertEqual(grades, {"m1": "A", "m2": "B", "m3": "C", "m4": "D"})

    def test_subject_means_and_undefined_scores(self):
        from segmentdb.evaluation import evaluate_predictions, subject_metrics

        frame = self.spark.sql("""
            SELECT 'model1' AS model, * FROM VALUES
                ('vitaldb', 'sbp', 'a', 100, 105),
                ('vitaldb', 'sbp', 'a', 110, 115),
                ('vitaldb', 'sbp', 'b', 100,  90),
                ('vitaldb', 'sbp', NULL, 100, 200),
                ('vitaldb', 'sbp', ' ', 100, 200),
                ('vitaldb', 'dbp', 'a',  80,  81),
                ('ppg-bp',  'sbp', 'a', 100, 102),
                ('ppg-bp',  'sbp', 'a', 100, 106)
            AS pairs(dataset, target, subject_id, label, prediction)
        """)
        detail = subject_metrics(frame).where("subject_id = 'b'").first()
        self.assertEqual(detail.n, 1)
        self.assertIsNone(detail.sde)
        self.assertEqual(detail.std, 0)
        summary = evaluate_predictions(frame, level="subject")
        self.assertNotIn("bhs_grade", summary.columns)
        stats = {(r.dataset, r.target): r for r in summary.collect()}
        bp = stats["vitaldb", "sbp"]
        self.assertEqual((bp.n, bp.n_sde, bp.n_r), (2, 1, 1))
        self.assertEqual((bp.me, bp.mae, bp.rmse), (-2.5, 7.5, 7.5))
        self.assertAlmostEqual(bp.r, 1)
        self.assertEqual(stats["vitaldb", "dbp"].me, 1)
        self.assertIsNone(stats["ppg-bp", "sbp"].r)
