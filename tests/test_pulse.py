import unittest

import numpy as np

from segmentdb.pulse import PULSE_TYPES, describe_pulse, pulse_features


class PulseTests(unittest.TestCase):
    def test_periodic_window(self):
        ppg = np.cos(2 * np.pi * np.arange(3000) / 100)
        features = describe_pulse(ppg)
        self.assertEqual(features, describe_pulse(ppg.tolist()))
        self.assertEqual(list(features), list(PULSE_TYPES))
        for name, value in features.items():
            if value is not None:
                self.assertIs(type(value), PULSE_TYPES[name])
                self.assertTrue(np.isfinite(value))
        self.assertAlmostEqual(features["pulse_pw"], 100, delta=1)
        self.assertAlmostEqual(features["pulse_f1"], 1.0, delta=0.02)
        self.assertAlmostEqual(features["pulse_a1"], 0.5, delta=0.02)
        self.assertIsNone(features["pulse_ai"])
        self.assertIsNone(features["pulse_on_area"])

    def test_short_clip_and_source_conventions(self):
        ppg = np.cos(2 * np.pi * np.arange(210) / 100)
        features = describe_pulse(ppg, short_clip=True)
        self.assertEqual(features["pulse_pw"], 100)
        self.assertEqual(features["pulse_so2_os_ratio"], round(25.5 / 24.5, 4))
        self.assertEqual(features["pulse_peak_mean_gap"], 0.5)
        self.assertEqual(features["pulse_pearson_kurtosis"], 1.5)
        self.assertEqual(features["pulse_k_index_ratio"], 0.01)
        self.assertIsNone(features["pulse_peak_gap"])
        self.assertTrue(0 < features["pulse_normalized_amplitude_entropy"] <= 1)
        self.assertEqual(describe_pulse(ppg[:90], short_clip=True), dict.fromkeys(PULSE_TYPES))

    def test_two_peak_landmarks_and_normalization(self):
        pulse = np.interp(np.arange(80), [0, 20, 35, 50, 80], [0, 1, 0.25, 0.5, 0])
        features = pulse_features(4 * pulse + 12)
        self.assertEqual(features["pulse_ai"], 0.5)
        self.assertEqual(features["pulse_an"], 0.25)
        self.assertEqual(features["pulse_peak_gap"], 30)
        self.assertEqual(features["pulse_st"], 20)
        self.assertEqual(features["pulse_dt"], 60)
        self.assertEqual(features["pulse_f1"], 1.25)
        self.assertAlmostEqual(features["pulse_on_area"], pulse[:35].sum())
        self.assertAlmostEqual(features["pulse_sd_area"], pulse[20:50].sum())
        self.assertAlmostEqual(features["pulse_do2_area"], pulse[50:].sum())
        self.assertEqual(features["pulse_pw75"], np.count_nonzero(pulse >= 0.75))
        self.assertEqual(features["pulse_dw50"], np.count_nonzero(pulse[20:] >= 0.5))

    def test_missing_or_unusable_signal(self):
        for ppg in (None, [], [0, 1, 0], np.ones(3000), np.full(3000, np.nan)):
            self.assertEqual(describe_pulse(ppg), dict.fromkeys(PULSE_TYPES))


if __name__ == "__main__":
    unittest.main()
