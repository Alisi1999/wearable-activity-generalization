"""Reproducible development folds built only from the official training split."""
import argparse
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from inspect_data import load_split

DEFAULT_SEED = 20261203
SCHEMES = ("random", "grouped")


def make_fold_assignments(labels, participants, scheme, n_splits=5, seed=DEFAULT_SEED):
    """Return the validation-fold number for every training window."""
    labels = np.asarray(labels)
    participants = np.asarray(participants)
    if labels.ndim != 1 or participants.ndim != 1 or labels.shape != participants.shape:
        raise ValueError("labels and participants must be matching one-dimensional arrays")
    if scheme not in SCHEMES:
        raise ValueError(f"scheme must be one of {SCHEMES}")
    if n_splits < 2:
        raise ValueError("n_splits must be at least 2")

    if scheme == "random":
        splitter = StratifiedKFold(
            n_splits=n_splits, shuffle=True, random_state=seed
        )
        split_iterator = splitter.split(np.zeros(labels.shape), labels)
    else:
        if np.unique(participants).size < n_splits:
            raise ValueError("grouped folds need at least one participant per fold")
        splitter = StratifiedGroupKFold(
            n_splits=n_splits, shuffle=True, random_state=seed
        )
        split_iterator = splitter.split(
            np.zeros(labels.shape), labels, groups=participants
        )

    assignments = np.full(labels.shape, -1, dtype=np.int8)
    for fold, (_, validation_indices) in enumerate(split_iterator):
        if np.any(assignments[validation_indices] != -1):
            raise RuntimeError("a window was assigned to multiple validation folds")
        assignments[validation_indices] = fold
    if np.any(assignments == -1):
        raise RuntimeError("some windows were not assigned to a validation fold")

    if scheme == "grouped":
        for participant in np.unique(participants):
            if np.unique(assignments[participants == participant]).size != 1:
                raise RuntimeError("a participant spans grouped validation folds")
    return assignments


def describe_folds(assignments, participants):
    """Return window and participant counts for each validation fold."""
    return [
        (
            fold,
            int(np.sum(assignments == fold)),
            int(np.unique(participants[assignments == fold]).size),
        )
        for fold in np.unique(assignments)
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_directory", type=Path)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    arguments = parser.parse_args()

    _, training_labels, training_participants = load_split(
        arguments.dataset_directory, "train"
    )
    for validation_scheme in SCHEMES:
        fold_ids = make_fold_assignments(
            training_labels,
            training_participants,
            validation_scheme,
            seed=arguments.seed,
        )
        print(validation_scheme)
        for fold, windows, participant_count in describe_folds(
            fold_ids, training_participants
        ):
            print(f"  fold {fold}: {windows} windows, {participant_count} participants")
