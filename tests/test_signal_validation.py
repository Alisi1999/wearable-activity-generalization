import contextlib
import io
import tempfile
import unittest
from pathlib import Path

import numpy as np

from inspect_data import CHANNELS, inspect, load_split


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

    def test_synthetic_channels_keep_window_time_channel_axis_order(self):
        time = np.arange(128, dtype=np.float32)
        expected = np.empty((2, 128, len(CHANNELS)), dtype=np.float32)
        for channel_index, channel in enumerate(CHANNELS):
            values = (
                np.arange(2, dtype=np.float32)[:, None] * 1000
                + time[None, :] * 10
                + channel_index
            )
            expected[:, :, channel_index] = values
            np.savetxt(self.signals / f"{channel}_train.txt", values)

        signals, labels, subjects = load_split(self.root, "train")

        self.assertEqual(signals.shape, (2, 128, 6))
        np.testing.assert_array_equal(signals, expected)
        np.testing.assert_array_equal(labels, [1, 2])
        np.testing.assert_array_equal(subjects, [1, 2])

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


class ParticipantSeparationTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        (self.root / "activity_labels.txt").write_text("1 WALKING\n2 SITTING\n")

    def write_split(self, split, subjects):
        folder = self.root / split
        signals = folder / "Inertial Signals"
        signals.mkdir(parents=True)
        np.savetxt(folder / f"subject_{split}.txt", subjects, fmt="%d")
        np.savetxt(folder / f"y_{split}.txt", [1, 2], fmt="%d")
        for channel_index, channel in enumerate(CHANNELS):
            np.savetxt(
                signals / f"{channel}_{split}.txt",
                np.full((2, 128), channel_index, dtype=np.float32),
            )

    def test_disjoint_official_style_splits_are_reported(self):
        self.write_split("train", [1, 2])
        self.write_split("test", [3, 4])
        output = io.StringIO()

        with contextlib.redirect_stdout(output):
            inspect(self.root)

        self.assertIn("train (2, 128, 6) participants: 2", output.getvalue())
        self.assertIn("test (2, 128, 6) participants: 2", output.getvalue())
        self.assertIn("Shared participant IDs: []", output.getvalue())

    def test_shared_participant_is_rejected(self):
        self.write_split("train", [1, 2])
        self.write_split("test", [2, 3])

        with contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(
                ValueError, "Official splits contain shared participants"
            ):
                inspect(self.root)
