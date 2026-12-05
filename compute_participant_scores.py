"""Compute paired participant scores from saved grouped OOF predictions."""
import argparse
import csv
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

from run_gyro_experiment import PREDICTIONS_FILE
from run_validation import SENSOR_CONDITIONS

OUTPUT_FILE = "participant_scores.csv"


def load_aligned_predictions(path):
    """Load conditions and prove their window metadata are exactly aligned."""
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))

    by_condition = {}
    for condition in SENSOR_CONDITIONS:
        condition_rows = [row for row in rows if row["condition"] == condition]
        condition_rows.sort(key=lambda row: int(row["window_index"]))
        if not condition_rows:
            raise RuntimeError(f"missing predictions for {condition}")
        by_condition[condition] = condition_rows

    if len(rows) != sum(len(value) for value in by_condition.values()):
        raise RuntimeError("prediction file contains an unknown condition")
    reference = by_condition["full_sensors"]
    if any(len(value) != len(reference) for value in by_condition.values()):
        raise RuntimeError("conditions contain different numbers of windows")

    metadata_fields = ("window_index", "participant", "label", "fold")
    for condition, condition_rows in by_condition.items():
        for field in metadata_fields:
            expected = np.array([int(row[field]) for row in reference])
            actual = np.array([int(row[field]) for row in condition_rows])
            np.testing.assert_array_equal(
                actual,
                expected,
                err_msg=f"{condition} does not share {field} with full_sensors",
            )
    return by_condition


def compute_scores(by_condition):
    reference = by_condition["full_sensors"]
    participants = np.array([int(row["participant"]) for row in reference])
    labels = np.array([int(row["label"]) for row in reference])
    folds = np.array([int(row["fold"]) for row in reference])
    activity_labels = np.unique(labels)
    predictions = {
        condition: np.array([int(row["prediction"]) for row in rows])
        for condition, rows in by_condition.items()
    }

    score_rows = []
    for participant in np.unique(participants):
        mask = participants == participant
        participant_folds = np.unique(folds[mask])
        if participant_folds.size != 1:
            raise RuntimeError(f"participant {participant} spans grouped folds")
        scores = {
            condition: f1_score(
                labels[mask],
                condition_predictions[mask],
                labels=activity_labels,
                average="macro",
                zero_division=0,
            )
            for condition, condition_predictions in predictions.items()
        }
        score_rows.append(
            {
                "participant": int(participant),
                "fold": int(participant_folds[0]),
                "windows": int(mask.sum()),
                "full_sensors_macro_f1": f"{scores['full_sensors']:.12f}",
                "accelerometer_only_macro_f1": (
                    f"{scores['accelerometer_only']:.12f}"
                ),
                "macro_f1_delta": (
                    f"{scores['accelerometer_only'] - scores['full_sensors']:.12f}"
                ),
            }
        )
    return score_rows


def write_scores(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=(
                "participant",
                "fold",
                "windows",
                "full_sensors_macro_f1",
                "accelerometer_only_macro_f1",
                "macro_f1_delta",
            ),
        )
        writer.writeheader()
        writer.writerows(rows)


def verify_scores(prediction_path, score_path):
    """Reload participant scores and reproduce them from measured OOF rows."""
    expected = compute_scores(load_aligned_predictions(prediction_path))
    with score_path.open(newline="") as handle:
        saved = list(csv.DictReader(handle))
    if len(saved) != len(expected):
        raise RuntimeError("participant score file has an unexpected number of rows")

    saved_by_participant = {int(row["participant"]): row for row in saved}
    if len(saved_by_participant) != len(saved):
        raise RuntimeError("participant score file contains duplicate participants")
    for expected_row in expected:
        participant = expected_row["participant"]
        saved_row = saved_by_participant.get(participant)
        if saved_row is None:
            raise RuntimeError(f"missing participant {participant}")
        for field in ("fold", "windows"):
            if int(saved_row[field]) != expected_row[field]:
                raise RuntimeError(f"{field} mismatch for participant {participant}")
        for field in (
            "full_sensors_macro_f1",
            "accelerometer_only_macro_f1",
            "macro_f1_delta",
        ):
            if not np.isclose(
                float(saved_row[field]), float(expected_row[field]), atol=1e-12
            ):
                raise RuntimeError(f"{field} mismatch for participant {participant}")
    if sum(int(row["windows"]) for row in saved) != len(
        load_aligned_predictions(prediction_path)["full_sensors"]
    ):
        raise RuntimeError("participant window counts do not cover every OOF prediction")


def run(results_directory):
    prediction_path = results_directory / PREDICTIONS_FILE
    score_path = results_directory / OUTPUT_FILE
    rows = compute_scores(load_aligned_predictions(prediction_path))
    write_scores(score_path, rows)
    verify_scores(prediction_path, score_path)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results_directory", type=Path, nargs="?", default=Path("results"))
    arguments = parser.parse_args()
    measured_rows = run(arguments.results_directory)
    deltas = np.array([float(row["macro_f1_delta"]) for row in measured_rows])
    print(f"Verified {len(measured_rows)} participant scores")
    print(
        "Accelerometer-only minus full-sensor participant macro-F1: "
        f"mean={deltas.mean():.12f}, median={np.median(deltas):.12f}, "
        f"improved={(deltas > 0).sum()}, worsened={(deltas < 0).sum()}"
    )
