import unittest

import numpy as np

from features import window_features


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
