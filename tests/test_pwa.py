"""Representative pulse and partition tests on synthetic signals."""

import unittest
from importlib.util import find_spec

import numpy as np


@unittest.skipUnless(find_spec("pyspark"), "requires the spark extra")
class PulseWaveTests(unittest.TestCase):
    def test_source_schema_and_landmarks(self):
        from segmentdb.pwa import PWA_FEATURES, describe_pwa

        pulse = np.interp(np.arange(80), [0, 20, 35, 50, 80], [0, 1, 0.25, 0.5, 0])
        row = describe_pwa(12 + pulse * 4)
        self.assertEqual(len(set(PWA_FEATURES)), 164)
        self.assertEqual(tuple(row)[-164:], PWA_FEATURES)
        self.assertEqual((row["PPG_S"], row["PPG_N_direct"], row["PPG_D"]), (20, 35, 50))
        self.assertEqual(row["PPG_N"], row["APG_e"])
        for wave in ("ppg_normalized", "vpg", "apg"):
            self.assertEqual(len(row[wave].split("|")), 80)
        self.assertEqual(row["AI"], 0.5)
        self.assertAlmostEqual(row["AN"], pulse[row["PPG_N"]], places=4)
        self.assertEqual(row["HR"], 80)
        self.assertEqual(row["DT"], 60)
        self.assertEqual(row["DeltaT"], 30)
        self.assertEqual(row["F1"], 1.25)
        self.assertEqual(row["A1_A2"], row["F1_F2"])
        self.assertNotEqual(row["A1_A2_corrected"], row["A1_A2"])
        self.assertEqual(row["VPG_wy_area"], row["VPG_Ow_area"])
        vpg = np.fromstring(row["vpg"], sep="|")
        self.assertAlmostEqual(
            row["VPG_wy_area_corrected"], vpg[row["VPG_w"]:row["VPG_y"]].sum(), places=4,
        )
        self.assertEqual(row["HR_p025"], np.count_nonzero(pulse >= 0.25))
        self.assertEqual(row["S_p05"] + row["D_p05"], row["HR_p05"])
        self.assertAlmostEqual(row["SD_area"], pulse[20:50].sum())
        for name in ("VPG_w", "VPG_x", "VPG_y", "VPG_z", "APG_a", "APG_b"):
            self.assertTrue(0 <= row[name] < len(pulse))
        for name in PWA_FEATURES:
            if row[name] is not None:
                self.assertIs(type(row[name]), float)
                self.assertTrue(np.isfinite(row[name]))

    def test_invalid_pulse(self):
        from segmentdb.pwa import describe_pwa

        for wave in (None, [], np.ones(50), np.full(50, np.nan), np.arange(10)):
            self.assertTrue(all(value is None for value in describe_pwa(wave).values()))

    def test_all_six_partition_layouts(self):
        from pyspark.sql import Row

        from segmentdb.preprocessing import SOURCES, encode_window
        from segmentdb.pwa import _pulse_fields, _representatives
        from segmentdb.pulse import select_pulse

        for dataset, source in SOURCES.items():
            with self.subTest(dataset=dataset):
                n = 210 if dataset == "ppg-bp" else 3000
                phase = np.arange(n) * 2 * np.pi / 100
                ppg = np.cos(phase) + 0.1 * np.sin(phase)
                channels = {"ppg": ppg}
                if len(source.columns) == 2:
                    channels.update(abp=100 + 20 * np.cos(phase))
                else:
                    length = 1 if dataset == "ppg-bp" else n
                    channels.update(sbp=[120] * length, dbp=[80] * length)
                record = Row(dataset=dataset, subject_id=None, subject_seg_id="r",
                             window_id=0, **encode_window(channels))
                fields = tuple(_pulse_fields(dataset))
                values, = _representatives([record], dataset=dataset, fields=fields)
                result = dict(zip(fields, values[len(record):]))
                self.assertAlmostEqual(result["sbp_median"], 120, delta=0.1)
                self.assertAlmostEqual(result["dbp_median"], 80, delta=0.1)
                self.assertIsNotNone(result["ppg_rep_pulse"])
                if dataset == "ring-bp-dynamic":
                    expected = select_pulse(ppg[::-1], seed=f"{dataset}|r|0")
                    np.testing.assert_allclose(
                        np.fromstring(result["ppg_rep_pulse"], sep="|"), expected.pulse,
                    )


@unittest.skipUnless(find_spec("pyspark"), "requires the spark extra")
class PulseJobTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from pyspark.sql import SparkSession

        cls.spark = (SparkSession.builder.master("local[2]").appName("SegmentDB PWA")
                     .config("spark.ui.enabled", "false")
                     .config("spark.sql.shuffle.partitions", 2).getOrCreate())

    @classmethod
    def tearDownClass(cls):
        cls.spark.stop()

    def test_two_stages_and_failed_selection(self):
        from segmentdb.preprocessing import encode_window
        from segmentdb.pwa import PWA_FEATURES, extract_pulses, extract_pulse_features
        from segmentdb.segmentation import segment_schema

        ppg = np.cos(2 * np.pi * np.arange(3000) / 100)
        rows = [
            dict(dataset="vitaldb", subject_id="a", subject_seg_id="r", window_id=i,
                 **encode_window({"ppg": wave, "abp": 100 + 20 * ppg}))
            for i, wave in enumerate((ppg, np.zeros_like(ppg)))
        ]
        segments = self.spark.createDataFrame(rows, segment_schema("vitaldb"))
        pulses = extract_pulses(segments, "vitaldb", partitions=2)
        valid, failed = pulses.orderBy("window_id").collect()
        self.assertIsNone(failed.ppg_rep_pulse)
        self.assertIn(str(valid.ppg_rep_pulse_idx), valid.ppg_pulse_valley_idxs.split("|"))
        self.assertEqual(valid.ppg_pulse_valley_idxs, valid.ppg_similiar_pulse_idxs)
        self.assertEqual(valid.ppg, rows[0]["ppg"])
        # Detach the second job from the first job's lineage.
        stored = self.spark.createDataFrame([valid, failed], pulses.schema)
        features = extract_pulse_features(stored, "vitaldb", partitions=1)
        self.assertEqual(tuple(features.columns[-164:]), PWA_FEATURES)
        self.assertEqual(len(set(name.lower() for name in features.columns)), len(features.columns))
        result, = features.collect()
        self.assertEqual(result.ppg_rep_pulse, valid.ppg_rep_pulse)
        self.assertEqual((result.subject_id, result.subject_seg_id, result.window_id), ("a", "r", 0))
        self.assertAlmostEqual(result.sbp, 120, delta=0.1)
        self.assertAlmostEqual(result.dbp, 80, delta=0.1)
        self.assertEqual(result.HR, len(result.ppg_rep_pulse.split("|")))

    def test_short_clip_and_separate_labels(self):
        from segmentdb.preprocessing import encode_window
        from segmentdb.pwa import extract_pulses
        from segmentdb.segmentation import segment_schema

        ppg = np.cos(2 * np.pi * np.arange(210) / 100)
        row = dict(dataset="ppg-bp", subject_id=None, subject_seg_id="clip", window_id=0,
                   **encode_window({"ppg": ppg, "sbp": [115], "dbp": [75]}))
        segments = self.spark.createDataFrame([row], segment_schema("ppg-bp"))
        pulse = extract_pulses(segments, "ppg-bp").first()
        self.assertEqual((pulse.sbp_median, pulse.dbp_median), (115, 75))
        self.assertEqual(len(pulse.ppg_raw_pulse.split("|")), 100)
        self.assertEqual(len(pulse.ppg_filter_pulse.split("|")), 100)
        normalized = np.fromstring(pulse.ppg_rep_pulse, sep="|")
        self.assertEqual((normalized.min(), normalized.max()), (0, 1))

    def test_original_pulse_rows(self):
        from segmentdb.pwa import extract_pulse_features

        pulse = "|".join(map(str, np.cos(np.linspace(-np.pi, np.pi, 100))))
        legacy = self.spark.createDataFrame(
            [("clip", "0", "110", "75", pulse), ("clip", "1", "110", "75", "e")],
            ["subject_seg_id", "window_id", "sbp_median", "dbp_median", "ppg_rep_pulse"],
        )
        row, = extract_pulse_features(legacy, "ppg-bp").collect()
        self.assertEqual(row.dataset, "ppg-bp")
        self.assertIsNone(row.subject_id)
        self.assertEqual((row.window_id, row.sbp, row.dbp), (0, 110, 75))
        self.assertEqual(row.HR, 100)
