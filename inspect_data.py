"""Inspect UCI HAR windowed signals without fitting a model."""
import argparse
from pathlib import Path

import numpy as np

CHANNELS = [f"{sensor}_{axis}" for sensor in ("total_acc", "body_gyro") for axis in "xyz"]


def load_split(root, split):
    folder = root / split
    subjects = np.loadtxt(folder / f"subject_{split}.txt", dtype=int)
    labels = np.loadtxt(folder / f"y_{split}.txt", dtype=int)
    channels = [
        np.loadtxt(folder / "Inertial Signals" / f"{name}_{split}.txt", dtype=np.float32)
        for name in CHANNELS
    ]
    signals = np.stack(channels, axis=-1)
    if signals.shape != (len(subjects), 128, 6) or labels.shape != subjects.shape:
        raise ValueError(f"Inconsistent dimensions in {split}")
    if not np.isfinite(signals).all():
        raise ValueError(f"Nonfinite values in {split}")
    return signals, labels, subjects


def inspect(root):
    names = dict(line.split(maxsplit=1) for line in (root / "activity_labels.txt").read_text().splitlines())
    print("Channels:", ", ".join(CHANNELS))
    participants = {}
    for split in ("train", "test"):
        signals, labels, subjects = load_split(root, split)
        participants[split] = set(subjects.tolist())
        print(split, signals.shape, "participants:", len(participants[split]))
        print("Activities:", ", ".join(names[str(i)] for i in np.unique(labels)))
    overlap = participants["train"] & participants["test"]
    print("Shared participant IDs:", sorted(overlap))
    if overlap:
        raise ValueError("Official splits contain shared participants")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_directory", type=Path)
    inspect(parser.parse_args().dataset_directory)
