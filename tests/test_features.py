import unittest

import numpy as np

from features import window_features, zero_gyroscope


class WindowFeatureTests(unittest.TestCase):
    def test_each_window_and_channel_is_summarized_independently(self):
        offsets = np.arange(6)
        signals = np.zeros((2, 128, 6)) + offsets
        signals[1] += 20
        signals[1, 64:] += 2 * offsets
        expected = [
            np.r_[offsets, np.zeros(6)],
            np.r_[20 + 2 * offsets, offsets],
        ]
        np.testing.assert_allclose(window_features(signals), expected)

    def test_zero_gyroscope_runs_before_features_without_touching_acceleration(self):
        signals = np.arange(2 * 128 * 6, dtype=float).reshape(2, 128, 6)
        original = signals.copy()

        transformed = zero_gyroscope(signals)
        transformed_features = window_features(transformed)
        intact_features = window_features(signals)

        np.testing.assert_array_equal(signals, original)
        np.testing.assert_array_equal(transformed[:, :, :3], signals[:, :, :3])
        np.testing.assert_array_equal(transformed[:, :, 3:6], 0)
        np.testing.assert_array_equal(transformed_features[:, 3:6], 0)
        np.testing.assert_array_equal(transformed_features[:, 9:12], 0)
        np.testing.assert_array_equal(
            transformed_features[:, [0, 1, 2, 6, 7, 8]],
            intact_features[:, [0, 1, 2, 6, 7, 8]],
        )
