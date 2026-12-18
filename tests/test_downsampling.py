import csv
import io
import tempfile
import unittest
from contextlib import redirect_stdout
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import numpy as np

from examples import downsampling


def clip():
    phase = 2 * np.pi * 1.25 * (np.arange(2100) / 1000)
    return np.sin(phase) + 0.2 * np.sin(2 * phase)


class DownsamplingTest(unittest.TestCase):
    def test_landmarks_half_prominence_width_and_upstroke_in_ms(self):
        # Peak at sample 1 is exactly at the 5% boundary and must be excluded.
        samples = np.array([0.4, 0.9, 0.5, 0, 0.2, 1, 0.5, 0] + [0.5] * 12)
        result = downsampling._features(samples, 10)
        np.testing.assert_array_equal(result["peak"], [500])
        np.testing.assert_array_equal(result["valley"], [300, 700])
        np.testing.assert_array_equal(result["max_slope"], [400])
        np.testing.assert_allclose(result["width"], [162.5])

    def test_independent_detection_at_both_rates_and_bad_samples(self):
        waveform = clip()
        dirty = np.r_[np.nan, -9999, waveform, np.inf]
        counts, pairs = downsampling.analyze([waveform, dirty, [], [1, 2], np.ones(2100)])
        self.assertEqual(counts, dict(clips=5, unusable=3, mismatched=0, slope_mismatches=0))
        for key, n in (("peak", 3), ("valley", 2), ("width", 3), ("max_slope", 2)):
            self.assertEqual(pairs[key].shape, (2 * n, 2))
            np.testing.assert_array_equal(pairs[key][:n], pairs[key][n:])
            if key != "width":
                np.testing.assert_array_equal(pairs[key][:, 1] % 10, 0)
        np.testing.assert_allclose(pairs["peak"][:3, 0], [177, 947, 1750], atol=5)
        np.testing.assert_allclose(pairs["width"][:3, 0], pairs["width"][:3, 1], atol=1)

    def test_do_not_pair_across_clips_after_a_mismatch(self):
        before = dict(peak=[500], valley=[200], width=[240], max_slope=[320])
        after = dict(peak=[510], valley=[210], width=[241], max_slope=[330])
        outputs = [
            before, dict(after, valley=[]),
            before, dict(after, max_slope=[]),
            dict(before, max_slope=[321]), after,
        ]
        with patch.object(downsampling, "_features", side_effect=outputs):
            counts, pairs = downsampling.analyze([clip()] * 3)
        self.assertEqual(counts["mismatched"], 1)
        self.assertEqual(counts["slope_mismatches"], 1)
        np.testing.assert_array_equal(pairs["peak"], [[500, 510], [500, 510]])
        np.testing.assert_array_equal(pairs["max_slope"], [[321, 330]])

    def test_bias_limits_and_rmse_pool_individual_measurements(self):
        pairs = np.array([[101, 100], [203, 200], [305, 300]])
        stats = downsampling.agreement(pairs)
        self.assertEqual(stats["n"], 3)
        self.assertAlmostEqual(stats["rmse_ms"], np.sqrt(35 / 3))
        self.assertEqual(stats["bias_ms"], 3)
        self.assertAlmostEqual(stats["lower_loa_ms"], 3 - 1.96 * 2)
        self.assertAlmostEqual(stats["upper_loa_ms"], 3 + 1.96 * 2)
        self.assertIsNone(downsampling.agreement(pairs[:1])["upper_loa_ms"])
        self.assertIsNone(downsampling.agreement(pairs[:0])["rmse_ms"])

    def test_cli_one_text_file_per_clip(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            (folder / "a.txt").write_text("\t".join(map(str, clip())), encoding="utf-8")
            np.savetxt(folder / "b.txt", clip())
            path = folder / "agreement.csv"
            with redirect_stdout(io.StringIO()) as output:
                downsampling.main([directory, "--csv", str(path)])
            self.assertIn("clips=2", output.getvalue())
            with path.open(encoding="utf-8", newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([r["feature"] for r in rows], ["peak", "valley", "width", "max_slope"])
            self.assertEqual([int(r["n"]) for r in rows], [6, 4, 6, 4])

    @unittest.skipUnless(find_spec("matplotlib"), "requires Matplotlib")
    def test_optional_plot(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "figure.png"
            _, pairs = downsampling.analyze([clip()])
            downsampling.plot_agreement(pairs, path)
            self.assertTrue(path.read_bytes().startswith(b"\x89PNG"))


if __name__ == "__main__":
    unittest.main()
