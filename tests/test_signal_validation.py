import tempfile
import unittest
from pathlib import Path

import numpy as np

from inspect_data import CHANNELS, load_split


class SignalValidationTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.signals = self.root / "train" / "Inertial Signals"
        self.signals.mkdir(parents=True)
        for name in ("subject", "y"):
            (self.signals.parent / f"{name}_train.txt").write_text("1\n2\n")

    def write_channels(self, width=128):
        for channel in CHANNELS:
            np.savetxt(self.signals / f"{channel}_train.txt", np.ones((2, width)))

    def test_nonfinite_reading_is_rejected(self):
        self.write_channels()
        for invalid in (np.nan, np.inf, -np.inf):
            with self.subTest(reading=invalid):
                values = np.ones((2, 128))
                values[1, 73] = invalid
                np.savetxt(self.signals / "body_gyro_z_train.txt", values)
                with self.assertRaisesRegex(ValueError, "Nonfinite values in train"):
                    load_split(self.root, "train")

    def test_window_must_have_128_readings(self):
        for width in (127, 129):
            with self.subTest(width=width):
                self.write_channels(width)
                with self.assertRaisesRegex(ValueError, "Inconsistent dimensions in train"):
                    load_split(self.root, "train")
        self.write_channels(128)
        signals, _, _ = load_split(self.root, "train")
        self.assertEqual(signals.shape, (2, 128, 6))
