"""Synthetic pulse features for the cross-dataset BP experiment."""

import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

import numpy as np


def _pulses():
    import pandas as pd

    from segmentdb.modeling import PULSE_COLUMNS

    rows = []
    for dataset, subjects in (("vitaldb", 10), ("ppg-bp", 2)):
        for subject in range(subjects):
            for window in range(4):
                value = float(subject + window)
                row = dict.fromkeys(PULSE_COLUMNS, 1.0)
                row.update(
                    dataset=dataset, subject_id=str(subject), subject_seg_id=f"{subject:03d}{window // 2}",
                    window_id=window % 2, sbp=100 + value, dbp=60 + 2 * value,
                    OS_area=value, HR=90.0, DT=50.0, HR_p075=40.0,
                    HR_p025=60.0, S_p025=10.0, D_p05=24.0, AN=None,
                )
                rows.append(row)
    return pd.DataFrame(rows)


@unittest.skipUnless(all(find_spec(pkg) for pkg in ("pandas", "sklearn", "pyarrow")),
                     "requires the models extra")
class ModelingTests(unittest.TestCase):
    def test_predictor_names_order_and_missing_values(self):
        from segmentdb.modeling import pulse_predictors

        frame = _pulses().iloc[[4, 8]].copy()
        frame.loc[4, "HR"] = -99999
        frame.loc[8, "SEN"] = np.inf
        x = pulse_predictors(frame)
        self.assertEqual(x.shape, (2, 31))
        self.assertEqual(list(x.columns[-6:]), ["PW", "PW75", "PW25", "SW25", "DW50", "ST"])
        self.assertEqual(list(x.loc[8].iloc[-6:]), [90, 40, 60, 10, 24, 40])
        self.assertTrue(np.isnan(x.loc[4, "ST"]))
        self.assertTrue(np.isnan(x.loc[8, "SEN"]))
        self.assertFalse(set(x.columns) & {"sbp", "dbp", "dataset", "subject_id"})

    def test_partitioned_and_flat_inputs_keep_recording_ids(self):
        from segmentdb.modeling import read_pulses

        frame = _pulses()
        with tempfile.TemporaryDirectory() as directory:
            for kind, parts in [("partitioned", ["subject_seg_id"]), ("flat", None)]:
                path = Path(directory) / kind
                frame.to_parquet(path, index=False, partition_cols=parts)
                loaded = read_pulses(path)
                self.assertCountEqual(loaded.subject_seg_id, frame.subject_seg_id)

    def test_split_by_subject_and_independent_of_input_order(self):
        from segmentdb.modeling import split_subjects

        frame = _pulses()
        train, test = split_subjects(frame)
        self.assertEqual(frame[train].dataset.unique().tolist(), ["vitaldb"])
        self.assertEqual(frame[train].subject_id.nunique(), 6)
        vital_test = frame[test & frame.dataset.eq("vitaldb")]
        self.assertEqual(vital_test.subject_id.nunique(), 4)
        self.assertFalse(set(vital_test.subject_id) & set(frame[train].subject_id))
        self.assertEqual(len(frame[test & frame.dataset.eq("ppg-bp")]), 8)
        reversed_train, _ = split_subjects(frame.iloc[::-1])
        self.assertTrue(train.equals(reversed_train.iloc[::-1]))
        frame.loc[0, "subject_id"] = None
        with self.assertRaisesRegex(ValueError, "subject_id"):
            split_subjects(frame)

    def test_both_targets_and_test_only_labels(self):
        from segmentdb.modeling import fit_predict, split_subjects

        frame = _pulses()
        _, test = split_subjects(frame)
        frame.loc[test, "sbp"] += 20
        frame.loc[test, "dbp"] -= 15
        frame.loc[frame.index[-1], "dbp"] = -99999
        out = fit_predict(frame)
        self.assertEqual(len(out), 2 * test.sum() - 1)
        self.assertEqual(set(out.model), {"linear_regression"})
        for target, shift in (("sbp", 20), ("dbp", -15)):
            predictions = out[out.target.eq(target)]
            np.testing.assert_allclose(predictions.label - predictions.prediction, shift)

    def test_original_split_is_vitaldb_only_and_rejects_leakage(self):
        from segmentdb.modeling import split_subjects

        frame = _pulses()
        with self.assertRaisesRegex(ValueError, "original_split"):
            split_subjects(frame, split="original")
        frame["original_split"] = np.where(frame.subject_id.eq("0"), "test", "train")
        for seed in (0, 17):
            train, test = split_subjects(frame, split="original", seed=seed)
            self.assertTrue(train.equals(frame.dataset.eq("vitaldb") & frame.subject_id.ne("0")))
            self.assertTrue(test.equals(~train))
        for value, error in [(None, "original_split"), ("other", "original_split"),
                             ("train", "both train and test")]:
            frame.loc[0, "original_split"] = value
            with self.assertRaisesRegex(ValueError, error):
                split_subjects(frame, split="original")
        frame["original_split"] = "train"
        with self.assertRaisesRegex(ValueError, "both train and test"):
            split_subjects(frame, split="original")

    def test_tml_cli_preserves_batches_and_missing_predictors(self):
        import pandas as pd

        from examples.train_vitaldb import main
        from segmentdb.modeling import PULSE_COLUMNS

        frame = _pulses().drop(columns="subject_seg_id")
        frame["AN"] = np.nan
        vital = frame[frame.dataset.eq("vitaldb")].copy()
        vital["original_split"] = np.where(vital.subject_id.astype(int) < 6, "train", "test")
        vital.loc[vital.original_split.eq("test"), ["sbp", "dbp"]] = 500
        external = frame[frame.dataset.eq("ppg-bp")].copy()
        external["batch"] = ["earlier", "earlier", "later", "later"] * 2
        external["original_split"] = np.where(external.subject_id.eq("0"), "train", "test")
        external[["sbp", "dbp"]] = 600
        missing = external.window_id.eq(0)
        external.loc[missing, list(PULSE_COLUMNS[6:])] = -99999.0
        external["HR"] = np.where(missing, "  ", "90")
        external.loc[missing, "SEN"] = np.nan
        ring = external[external.batch.eq("later")].assign(dataset="ring-bp-dynamic")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, data in (("vital", vital), ("ppg", external), ("ring", ring)):
                data.to_parquet(root / name, index=False)
            main([str(root / "vital"), str(root / "out"), "--tml", "--external",
                  str(root / "ppg"), "--external", str(root / "ring")])
            files = {p.name for p in (root / "out").iterdir()}
            self.assertEqual(files, {"ppg-bp.parquet", "ring-bp-dynamic.parquet"})
            for dataset, source in (("ppg-bp", external), ("ring-bp-dynamic", ring)):
                out = pd.read_parquet(root / "out" / f"{dataset}.parquet")
                keys = ["dataset", "subject_id", "window_id", "batch"]
                self.assertEqual(list(out), [*keys, "model", "target", "prediction"])
                self.assertEqual(out.prediction.dtype, np.float64)
                self.assertEqual(len(out), 2 * len(source))
                for target, expected in (("SBP", 104), ("DBP", 68)):
                    rows = out[out.target.eq(target)]
                    pd.testing.assert_frame_equal(rows[keys].reset_index(drop=True),
                                                  source[keys].reset_index(drop=True))
                    # Fully missing rows use the VitalDB train mean OS_area of 4.
                    np.testing.assert_allclose(rows[rows.window_id.eq(0)].prediction, expected)

    def test_tml_rejects_duplicate_keys_or_test_preprocessing(self):
        from segmentdb.modeling import fit_predict

        frame = _pulses().assign(batch="later")
        with self.assertRaisesRegex(ValueError, "duplicate"):
            fit_predict(frame, tml=True)
        with self.assertRaisesRegex(ValueError, "training-only"):
            fit_predict(frame, tml=True, subject_preprocessing=True)

    def test_subject_preprocessing_is_opt_in(self):
        from segmentdb.modeling import fit_predict

        frame = _pulses()
        frame.loc[frame.dataset.eq("ppg-bp"), "OS_area"] = [10, 10, 10, np.nan, 40, 40, 40, np.nan]
        clean = fit_predict(frame)
        legacy = fit_predict(frame, subject_preprocessing=True)
        mask = legacy.dataset.eq("ppg-bp") & legacy.target.eq("sbp")
        np.testing.assert_allclose(legacy[mask].prediction, [110] * 4 + [140] * 4)
        self.assertFalse(np.allclose(clean[mask].prediction, legacy[mask].prediction))

    def test_knn_grid_search(self):
        from segmentdb.modeling import fit_predict

        out = fit_predict(_pulses(), model="knn", tune=True)
        self.assertEqual(len(out), 48)
        self.assertTrue(np.isfinite(out.prediction).all())
