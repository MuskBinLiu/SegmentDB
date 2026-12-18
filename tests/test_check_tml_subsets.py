"""Exercise the offline checker with generated record groups and predictions."""

from contextlib import redirect_stderr, redirect_stdout
import hashlib
from importlib.util import find_spec
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np


@unittest.skipUnless(all(find_spec(pkg) for pkg in ("pandas", "pyarrow")), "requires the models extra")
class TestSubsetChecks(unittest.TestCase):
    def setUp(self):
        from examples import check_tml_subsets

        self.checker = check_tml_subsets
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.build("ppg-bp", 73, 77)

    def build(self, dataset, groups, windows):
        import pandas as pd

        from segmentdb.modeling import MODELS, PULSE_COLUMNS

        self.folder = self.root / f"{dataset}-test"
        self.folder.mkdir()
        self.manifest = dict(dataset=dataset, schema_version=1, files={})
        self.counts = dict(records=groups, windows=windows)
        index = np.repeat(np.arange(windows), 2)
        ids = [f"synthetic-{i % groups}" for i in index]
        self.history = pd.DataFrame(dict(
            dataset=dataset, subject_id=ids, subject_seg_id=ids, window_id=index // groups,
            batch=["earlier", "later"] * windows, original_split="test", sbp=115., dbp=70.,
            **dict.fromkeys(PULSE_COLUMNS[6:], np.nan),
        ))
        self.history.loc[:1, "HR"] = [0.7, 0.8]
        self.single = self.history.iloc[::-2].reset_index(drop=True)
        keys = self.history[["dataset", "subject_id", "window_id"]]
        self.predictions = pd.concat([
            keys.assign(model=model, target=target, prediction_slot=[1, 0] * windows, prediction=101.)
            for model in MODELS for target in ("SBP", "DBP")
        ], ignore_index=True)
        self.save("test-scores.csv", b"metric,value\nMAE,1\n")
        self.save("historical-test.parquet", self.history)
        self.save("deduplicated-test.parquet", self.single)
        self.save("archive-predictions.parquet", self.predictions)

    def save(self, name, data):
        info = {}
        if not isinstance(data, bytes):
            info.update(self.counts, rows=len(data))
            data = data.to_parquet(index=False)
        (self.folder / name).write_bytes(data)
        info["sha256"] = hashlib.sha256(data).hexdigest()
        self.manifest["files"][name] = info
        self.write_manifest()

    def write_manifest(self):
        (self.folder / "manifest.json").write_text(json.dumps(self.manifest), encoding="utf-8")

    def test_both_cohorts_unordered_rows_and_only_aggregate_output(self):
        self.build("ring-bp-dynamic", 10, 174)
        before = {p: p.read_bytes() for p in self.root.rglob("*") if p.is_file()}
        with redirect_stdout(StringIO()) as output, patch.object(self.checker.tml, "evaluate") as score:
            self.checker.main(["--root", str(self.root)])
        score.assert_not_called()
        lines = output.getvalue().splitlines()
        self.assertEqual(len(lines), 2)
        self.assertIn("ppg-bp: OK, 73 groups, 154 historical rows, 77 distinct windows", lines[0])
        self.assertIn("ring-bp-dynamic: OK, 10 groups, 348 historical rows, 174 distinct windows", lines[1])
        self.assertNotIn("synthetic-", output.getvalue())
        self.assertEqual(before, {p: p.read_bytes() for p in self.root.rglob("*") if p.is_file()})

    def test_single_cohort_and_all_payload_digests(self):
        args = ["--root", str(self.root), "--dataset", "ppg-bp"]
        with redirect_stdout(StringIO()) as output:
            self.checker.main(args)
        self.assertEqual(len(output.getvalue().splitlines()), 1)
        for name in self.manifest["files"]:
            path = self.folder / name
            original = path.read_bytes()
            path.write_bytes(b"changed")
            with self.subTest(name=name), redirect_stderr(StringIO()) as error, self.assertRaises(SystemExit):
                self.checker.main(args)
            self.assertIn(f"SHA-256 mismatch for {name}", error.getvalue())
            path.write_bytes(original)

    def test_reject_manifest_paths_and_wrong_counts(self):
        files = self.manifest["files"]
        files["../outside"] = files.pop("test-scores.csv")
        self.write_manifest()
        with self.assertRaisesRegex(ValueError, "four test payloads"):
            self.checker.check_subset(self.root, "ppg-bp")
        files["test-scores.csv"] = files.pop("../outside")
        files["historical-test.parquet"]["records"] = 1
        self.write_manifest()
        with self.assertRaisesRegex(ValueError, "manifest counts"):
            self.checker.check_subset(self.root, "ppg-bp")

    def test_wrong_group_count_split_batch_and_conflicting_labels(self):
        frame = self.history
        fewer = frame.copy()
        group = fewer.subject_id.eq("synthetic-72")
        fewer.loc[group, ["subject_id", "subject_seg_id", "window_id"]] = ["synthetic-1", "synthetic-1", 20]
        for invalid, reason in [
            (fewer, "group and window counts"),
            (frame.iloc[2:], "group and window counts"),
            (frame.assign(original_split="train"), "original_split test"),
            (frame.assign(batch="later"), "Duplicate row key"),
            (frame.assign(sbp=np.arange(len(frame))), "BP labels"),
        ]:
            self.save("historical-test.parquet", invalid)
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, reason):
                self.checker.check_subset(self.root, "ppg-bp")

    def test_deduplication_checks_features_exactly(self):
        self.single.loc[len(self.single) - 1, "HR"] += 1e-12
        self.save("deduplicated-test.parquet", self.single)
        with self.assertRaisesRegex(ValueError, "later batch"):
            self.checker.check_subset(self.root, "ppg-bp")

    def test_prediction_coverage_even_after_updating_hashes(self):
        for column, value in [("model", "unknown"), ("target", "other"), ("window_id", 999),
                              ("prediction_slot", 0), ("prediction_slot", 2), ("prediction", np.inf)]:
            invalid = self.predictions.copy()
            invalid.loc[0, column] = value
            self.save("archive-predictions.parquet", invalid)
            with self.subTest(column=column, value=value), self.assertRaises(ValueError):
                self.checker.check_subset(self.root, "ppg-bp")
        self.save("archive-predictions.parquet", self.predictions.iloc[1:])
        with self.assertRaisesRegex(ValueError, "both archive slots"):
            self.checker.check_subset(self.root, "ppg-bp")
