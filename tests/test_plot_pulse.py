"""Read a synthetic partitioned pulse table and render it without identifiers."""

from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np


@unittest.skipUnless(find_spec("pyarrow") and find_spec("matplotlib"),
                     "requires PyArrow and Matplotlib")
class PlotPulseTests(unittest.TestCase):
    def test_first_valid_pulse_and_direct_notch(self):
        import pyarrow as pa
        import pyarrow.parquet as pq
        from examples.plot_pulse import main, read_pulse

        x = np.interp(np.arange(80), [0, 20, 35, 50, 80], [0, 1, 0.25, 0.5, 0])

        def encode(values):
            return "|".join(map(str, values))

        row = {
            "dataset": "vitaldb", "subject_id": "synthetic-private-key",
            "ppg_rep_pulse": encode(2 + 3 * x), "ppg_normalized": encode(x),
            "vpg": encode(np.r_[0, np.diff(x)]), "apg": encode(np.r_[0, 0, np.diff(x, 2)]),
            "PPG_O": 0, "PPG_S": 20, "PPG_N": 60, "PPG_N_direct": 35, "PPG_D": 50,
            "VPG_w": 10, "VPG_x": 20, "VPG_y": 30, "VPG_z": None,
            "APG_a": 5, "APG_b": 20, "APG_c": 35, "APG_d": 50, "APG_e": 60, "APG_f": None,
        }
        with TemporaryDirectory() as temp:
            root = Path(temp)
            folder = root / "rows" / "subject_seg_id=synthetic-recording-key"
            folder.mkdir(parents=True)
            rows = [dict(row, dataset="bcg"), dict(row, apg=None), row]
            pq.write_table(pa.Table.from_pylist(rows), folder / "part.parquet")
            waves, marks = read_pulse(root / "rows", "vitaldb")
            np.testing.assert_allclose(waves[1], x)
            self.assertEqual(marks[1]["N"], 35)
            self.assertNotIn("z", marks[2])
            with self.assertRaisesRegex(ValueError, "No valid"):
                read_pulse(root / "rows", "queensland")
            output = root / "plot.svg"
            main([str(root / "rows"), str(output), "--dataset", "vitaldb"])
            svg = output.read_text(encoding="utf-8")
            self.assertIn("<svg", svg)
            self.assertNotIn("synthetic-private-key", svg)
            self.assertNotIn("synthetic-recording-key", svg)
