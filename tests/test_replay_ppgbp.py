"""Offline PPG-BP replay tests using synthetic clips and a generated workbook."""

import hashlib
from importlib.util import find_spec
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

from segmentdb.ppgbp import feature_batches, replay_windows


def _clip():
    # Three cycles produce two eligible interior gaps on the 100 Hz grid.
    return np.cos(6 * np.pi * np.arange(2100) / 2100)


class HistoricalPulseTests(unittest.TestCase):
    def test_saved_choice_and_retained_empty_window(self):
        self.assertEqual(list(replay_windows([_clip()], 1)), [(1, None)])
        clips = [np.zeros(4200), np.zeros(2100), _clip()]
        empty, selected = replay_windows(clips, 3, second_choice=True)
        # The double-length clip is skipped. Too few spline knots retain an empty row.
        self.assertEqual(empty, (2, None))
        number, beat = selected
        self.assertEqual((number, len(beat)), (3, 70))
        self.assertEqual((beat.min(), beat.max()), (0, 1))

    def test_invalid_clip_and_stop_position(self):
        for clips, stop in [([_clip()], 0), ([_clip()], 2), ([np.ones(2099)], 1),
                            ([np.full(2100, np.nan)], 1)]:
            with self.subTest(stop=stop), self.assertRaises(ValueError):
                list(replay_windows(clips, stop))

    def test_entropy_changes_only_two_columns(self):
        pulse = np.interp(np.arange(80), [0, 17, 28, 43, 80], [0, 1, 0.22, 0.57, 0])
        earlier, later = feature_batches(pulse)
        self.assertEqual(len(earlier), 30)
        self.assertEqual({k for k in earlier if earlier[k] != later[k]}, {"Hx", "SEN"})
        self.assertEqual((earlier["Hx"], earlier["SEN"]), (6.3219, 1.0))
        self.assertEqual((later["Hx"], later["SEN"]), (5.7375, 0.9794))
        for batch in feature_batches(None):
            self.assertEqual(batch, dict.fromkeys(earlier))


@unittest.skipUnless(all(find_spec(p) for p in ("openpyxl", "pandas", "pyarrow")),
                     "requires the ppgbp extra")
class LocalReplayTests(unittest.TestCase):
    def test_split_schema_and_one_based_positions(self):
        from examples import replay_ppgbp as replay

        rules = replay._rules()
        self.assertEqual(set(rules), {"test_positions", "last_clip", "second_choice_positions"})
        stops = rules["last_clip"]
        self.assertEqual(len(stops), 219)
        self.assertEqual(set(stops), {1, 2, 3})
        for key, count in [("test_positions", 73), ("second_choice_positions", 65)]:
            positions = rules[key]
            self.assertEqual(len(positions), count)
            self.assertEqual(positions, sorted(set(positions)))
            self.assertTrue(all(1 <= n <= len(stops) for n in positions))

    def test_source_and_split_guards(self):
        from examples import replay_ppgbp as replay

        with TemporaryDirectory() as folder:
            path = Path(folder) / "invalid.zip"
            path.write_bytes(b"wrong version")
            with self.assertRaisesRegex(ValueError, "Figshare"):
                replay.build(path, folder)
            self.assertFalse((Path(folder) / "ppg-bp-test").exists())
            path.write_text("{}", encoding="utf-8")
            with patch.object(replay, "SPLIT", path), self.assertRaisesRegex(ValueError, "split"):
                replay._rules()

    def test_local_build_keeps_test_rows_and_verifies_both_versions(self):
        import pandas as pd
        from openpyxl import Workbook
        from examples import replay_ppgbp as replay

        book = Workbook()
        sheet = book.active
        sheet.title = "cardiovascular dataset"
        sheet.append(["Synthetic example"])
        sheet.append(["", "subject_ID", "", "", "", "", "SBP", "DBP"])
        for n in reversed(range(219)):
            sheet.append([None, 9000 + n, None, None, None, None, 110 + n % 20, 70])
        workbook = BytesIO()
        book.save(workbook)
        # Only the first group in numeric key order has clips. Reading a train
        # clip in test mode would fail because the archive deliberately omits it.
        rules = dict(test_positions=[1], last_clip=[2] + [1] * 218, second_choice_positions=[1])
        with TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "synthetic.zip"
            with ZipFile(source, "w") as archive:
                archive.writestr("Data File/PPG-BP dataset.xlsx", workbook.getvalue())
                archive.writestr("Data File/0_subject/9000_1.txt", "0 " * 2100)
                archive.writestr("Data File/0_subject/9000_2.txt", " ".join(map(str, _clip())))
            with ZipFile(source) as archive:
                expected = replay._replay(archive, rules, "test")
            self.assertEqual(expected.subject_id.unique().tolist(), ["p001"])
            self.assertEqual(expected.original_split.unique().tolist(), ["test"])
            self.assertEqual(expected.window_id.tolist(), [0, 0, 1, 1])
            self.assertTrue(expected.sbp.eq(110).all())
            with patch.object(replay, "SOURCE_SHA256", hashlib.sha256(source.read_bytes()).hexdigest()), \
                    patch.object(replay, "_rules", return_value=rules), \
                    patch.dict(replay.EXPECTED, test=replay._fingerprint(expected)):
                counts = replay.build(source, root)
                self.assertEqual(counts, dict(groups=1, windows=2, historical_rows=4,
                                              windows_without_features=1))
                output = root / "ppg-bp-test"
                meta = json.loads((output / "replay.json").read_text(encoding="utf-8"))
                self.assertEqual(meta["counts"], counts)
                self.assertEqual({p.name for p in output.iterdir()},
                                 {"historical-test.parquet", "deduplicated-test.parquet", "replay.json"})
                for name, digest in meta["file_sha256"].items():
                    self.assertEqual(digest, hashlib.sha256((output / name).read_bytes()).hexdigest())
                history = pd.read_parquet(output / "historical-test.parquet")
                single = pd.read_parquet(output / "deduplicated-test.parquet")
                pd.testing.assert_frame_equal(history, expected)
                pd.testing.assert_frame_equal(single, expected.iloc[[1, 3]].reset_index(drop=True))
                with self.assertRaises(FileExistsError):
                    replay.build(source, root)
                with self.assertRaisesRegex(ValueError, "later"):
                    replay._validate(history, single.assign(dbp=0), "test")
                with self.assertRaisesRegex(ValueError, "historical"):
                    replay._validate(history.assign(Hx=0), single, "test")
