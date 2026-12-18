"""Exercise the CSV export readers with small, synthetic recordings."""

import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory


@unittest.skipUnless(find_spec("pyspark"), "requires the spark extra")
class IngestTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from pyspark.sql import SparkSession

        cls.spark = (SparkSession.builder.master("local[2]").appName("SegmentDB ingestion")
                     .config("spark.ui.enabled", "false")
                     .config("spark.sql.shuffle.partitions", 2).getOrCreate())

    @classmethod
    def tearDownClass(cls):
        cls.spark.stop()

    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def write_csv(self, name, data):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(data, encoding="utf-8")
        return path

    def test_vitaldb_selects_first_available_case_then_matches_files(self):
        from segmentdb.ingest import load_vitaldb

        self.write_csv("vital_info/clinical_data.csv",
                       "subjectid,caseid,available\n001,10,1\n001,1,0\n001,2,1\n"
                       "002,3,1\n003,4,1\n003,5,1\n")
        # No file for case 4. A later case must not silently replace it.
        for case in (1, 2, 3, 5, 10, 11):
            self.write_csv(f"art_ppg_files/caseid_{case}_art_ppg.csv",
                           "index,SNUADC/PLETH,SNUADC/ART\n11,2,115\n9,1,75\n")
        self.write_csv("art_ppg_files/other.csv", "description\nignore\n")
        rows = load_vitaldb(self.spark, self.root).orderBy("subject_seg_id", "index").collect()
        self.assertEqual(
            [(r.subject_id, r.subject_seg_id, r["index"], r["SNUADC/ART"]) for r in rows],
            [("001", "caseid_2_art_ppg", 0, "75"), ("001", "caseid_2_art_ppg", 1, "115"),
             ("002", "caseid_3_art_ppg", 0, "75"), ("002", "caseid_3_art_ppg", 1, "115")],
        )

    def test_relative_paths_keep_recordings_separate(self):
        from segmentdb.ingest import load_recordings

        for directory in ("a", "b"):
            self.write_csv(f"{directory}/data.csv",
                           "time,person,ppg_infrared,sbp,dbp\n"
                           "10.5,007,3,122,79\n2.5,007,1,117,75\n10.1,007,2,120,80\n")
        frame = load_recordings(self.spark, self.root, "ring-bp-dynamic",
                                order_col="time", subject_col="person")
        rows = frame.orderBy("subject_seg_id", "index").collect()
        self.assertEqual(
            [(r.subject_seg_id, r.subject_id, r["index"], r.ppg_infrared) for r in rows],
            [(f"{folder}/data", "007", i, str(i + 1)) for folder in ("a", "b") for i in range(3)],
        )

    def test_mimic_counts_paired_samples_across_recordings_without_removing_gaps(self):
        from segmentdb.ingest import load_mimic

        header = "tick,PPG,ABP\n"
        self.write_csv("001/a.csv", header + "2,20,90\n0,10,80\n1,,85\n")
        self.write_csv("001/b.csv", header + "0,30,100\n1,NaN,95\n")
        self.write_csv("002/a.csv", header + "0,10,80\n1,20,90\n2,30,\n3,,95\n4,NaN,99\n5,2,Inf\n")
        self.write_csv("003/a.csv", header + "0,10,80\n1,20,90\n2,30,100\n")
        # Exactly three paired samples qualify. Subject 002 has only two.
        selected = load_mimic(self.spark, self.root, order_col="tick", min_minutes=3 / (125 * 60))
        rows = selected.orderBy("subject_seg_id", "index").collect()
        self.assertEqual(
            [(r.subject_id, r.subject_seg_id, r["index"], r.PPG) for r in rows],
            [("001", "001/a", 0, "10"), ("001", "001/a", 1, None), ("001", "001/a", 2, "20"),
             ("001", "001/b", 0, "30"), ("001", "001/b", 1, "NaN"),
             ("003", "003/a", 0, "10"), ("003", "003/a", 1, "20"), ("003", "003/a", 2, "30")],
        )

    def test_mimic_duration_and_channels(self):
        from segmentdb.ingest import load_mimic

        self.write_csv("demo/001/wave.csv", "index,PPG,ABP\n0,,90\n")
        root = self.root / "demo"
        self.assertEqual(load_mimic(self.spark, root, min_minutes=0).first().subject_id, "001")
        self.assertEqual(load_mimic(self.spark, root).count(), 0)
        with self.assertRaisesRegex(ValueError, "min_minutes"):
            load_mimic(self.spark, root, min_minutes=-1)
        self.write_csv("other/002/wave.csv", "index,PPG\n0,1\n")
        with self.assertRaisesRegex(ValueError, "ABP"):
            load_mimic(self.spark, self.root / "other", min_minutes=0)

    def test_mimic_file_order_retains_blank_samples(self):
        from segmentdb.ingest import load_mimic

        for key in ("001", "002"):
            self.write_csv(f"{key}/wave.csv", "PPG,ABP\n9,110\n,100\n-1,80\n")
        samples = load_mimic(self.spark, self.root, order_col=None, min_minutes=0)
        rows = samples.repartition(2).orderBy("subject_seg_id", "index").collect()
        self.assertEqual(
            [(r.subject_id, r["index"], r.PPG) for r in rows],
            [(key, i, value) for key in ("001", "002") for i, value in enumerate(("9", None, "-1"))],
        )

    def test_file_order_selects_waveforms_beside_metadata(self):
        from segmentdb.ingest import load_recordings

        self.write_csv("clip/info.csv", "note\nmetadata\n")
        self.write_csv("clip/data.csv", "person,ppg_infrared,sbp,dbp\n"
                       '"subject,1",50,110,60\n"subject,1",20,115,80\n')
        samples = load_recordings(self.spark, self.root, "ring-bp-dynamic", order_col=None,
                                  subject_col="person", pattern="data.csv")
        rows = samples.orderBy("index").collect()
        self.assertEqual([(r.subject_id, r.subject_seg_id, r.ppg_infrared) for r in rows],
                         [("subject,1", "clip/data", "50"), ("subject,1", "clip/data", "20")])

    def test_single_recording_keeps_source_units_and_no_subject(self):
        from segmentdb.ingest import load_recordings
        from segmentdb.segmentation import segment_recordings

        path = self.write_csv("two words/wave.csv", "t,PPG,reBAP\n" +
                              "".join(f"{i},4,0.87\n" for i in range(10)))
        frame = load_recordings(self.spark, path, "bcg", order_col="t")
        self.assertEqual(frame.first().asDict(),
                         {"subject_seg_id": "wave", "index": 0, "PPG": "4", "reBAP": "0.87"})
        row = segment_recordings(frame, "bcg").first()
        self.assertIsNone(row.subject_id)
        self.assertEqual(row.ppg_length, 1)
        self.assertAlmostEqual(float(row.abp), 87.0)
        with self.assertRaisesRegex(ValueError, "Missing CSV column"):
            load_recordings(self.spark, path, "bcg", order_col="missing")

    def test_rejects_ambiguous_sample_order(self):
        from py4j.protocol import Py4JJavaError

        from segmentdb.ingest import load_recordings

        path = self.write_csv("sample.csv", "time,PPG,ABP\n1,10,70\n1.0,11,80\n")
        frame = load_recordings(self.spark, path, "mimic-iii", order_col="time")
        with self.assertRaisesRegex(Py4JJavaError, "Sample order must be numeric and unique"):
            frame.collect()


if __name__ == "__main__":
    unittest.main()
