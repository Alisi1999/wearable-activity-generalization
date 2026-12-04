"""Run paired full-sensor and zero-gyroscope grouped validation."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import sklearn
from sklearn.metrics import f1_score

from folds import DEFAULT_SEED, make_fold_assignments
from inspect_data import load_split
from run_validation import SENSOR_CONDITIONS, cross_validate_sensor_condition

PREDICTIONS_FILE = "gyro_condition_oof_predictions.csv"
SCORES_FILE = "gyro_condition_fold_scores.csv"
SUMMARY_FILE = "gyro_condition_summary.json"


def _write_csv(path, fieldnames, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def verify_outputs(output_directory, labels, participants, assignments):
    """Reload paired artifacts and recompute every assignment and fold score."""
    with (output_directory / PREDICTIONS_FILE).open(newline="") as handle:
        prediction_rows = list(csv.DictReader(handle))
    with (output_directory / SCORES_FILE).open(newline="") as handle:
        score_rows = list(csv.DictReader(handle))

    expected_indices = np.arange(labels.size)
    predictions_by_condition = {}
    for condition in SENSOR_CONDITIONS:
        rows = [row for row in prediction_rows if row["condition"] == condition]
        rows.sort(key=lambda row: int(row["window_index"]))
        if len(rows) != labels.size:
            raise RuntimeError(f"{condition} must contain one prediction per window")

        indices = np.array([int(row["window_index"]) for row in rows])
        saved_participants = np.array([int(row["participant"]) for row in rows])
        saved_labels = np.array([int(row["label"]) for row in rows])
        saved_folds = np.array([int(row["fold"]) for row in rows])
        saved_predictions = np.array([int(row["prediction"]) for row in rows])
        np.testing.assert_array_equal(indices, expected_indices)
        np.testing.assert_array_equal(saved_participants, participants)
        np.testing.assert_array_equal(saved_labels, labels)
        np.testing.assert_array_equal(saved_folds, assignments)
        if not np.isin(saved_predictions, np.unique(labels)).all():
            raise RuntimeError(f"{condition} contains an unknown predicted class")
        predictions_by_condition[condition] = saved_predictions

    if len(prediction_rows) != labels.size * len(SENSOR_CONDITIONS):
        raise RuntimeError("prediction file contains unexpected conditions or rows")

    folds = np.unique(assignments)
    if len(score_rows) != folds.size:
        raise RuntimeError("paired score file must contain one row per grouped fold")
    for fold in folds:
        mask = assignments == fold
        matching = [row for row in score_rows if int(row["fold"]) == fold]
        if len(matching) != 1:
            raise RuntimeError(f"missing or duplicate paired score for fold {fold}")
        row = matching[0]
        if int(row["windows"]) != int(mask.sum()):
            raise RuntimeError(f"wrong window count for fold {fold}")
        if int(row["participants"]) != np.unique(participants[mask]).size:
            raise RuntimeError(f"wrong participant count for fold {fold}")

        measured = {}
        for condition in SENSOR_CONDITIONS:
            measured[condition] = f1_score(
                labels[mask], predictions_by_condition[condition][mask], average="macro"
            )
            if not np.isclose(
                float(row[f"{condition}_macro_f1"]),
                measured[condition],
                atol=1e-12,
            ):
                raise RuntimeError(f"score mismatch for {condition} fold {fold}")
        measured_delta = measured["accelerometer_only"] - measured["full_sensors"]
        if not np.isclose(float(row["macro_f1_delta"]), measured_delta, atol=1e-12):
            raise RuntimeError(f"paired score delta mismatch for fold {fold}")

    for participant in np.unique(participants):
        if np.unique(assignments[participants == participant]).size != 1:
            raise RuntimeError("a participant spans grouped folds")


def run(dataset_directory, output_directory, seed=DEFAULT_SEED):
    signals, labels, participants = load_split(dataset_directory, "train")
    assignments = make_fold_assignments(
        labels, participants, "grouped", seed=seed
    )
    output_directory.mkdir(parents=True, exist_ok=True)

    prediction_rows = []
    scores_by_condition = {}
    for condition in SENSOR_CONDITIONS:
        predictions, scores, _ = cross_validate_sensor_condition(
            signals, labels, assignments, condition, seed=seed
        )
        scores_by_condition[condition] = scores
        for index in range(labels.size):
            prediction_rows.append(
                {
                    "condition": condition,
                    "window_index": index,
                    "participant": int(participants[index]),
                    "label": int(labels[index]),
                    "fold": int(assignments[index]),
                    "prediction": int(predictions[index]),
                }
            )

    score_rows = []
    for position, fold in enumerate(np.unique(assignments)):
        full_score = scores_by_condition["full_sensors"][position]
        accelerometer_score = scores_by_condition["accelerometer_only"][position]
        mask = assignments == fold
        score_rows.append(
            {
                "fold": int(fold),
                "windows": int(mask.sum()),
                "participants": int(np.unique(participants[mask]).size),
                "full_sensors_macro_f1": f"{full_score:.12f}",
                "accelerometer_only_macro_f1": f"{accelerometer_score:.12f}",
                "macro_f1_delta": f"{accelerometer_score - full_score:.12f}",
            }
        )

    _write_csv(
        output_directory / PREDICTIONS_FILE,
        ("condition", "window_index", "participant", "label", "fold", "prediction"),
        prediction_rows,
    )
    _write_csv(
        output_directory / SCORES_FILE,
        (
            "fold",
            "windows",
            "participants",
            "full_sensors_macro_f1",
            "accelerometer_only_macro_f1",
            "macro_f1_delta",
        ),
        score_rows,
    )

    deltas = (
        scores_by_condition["accelerometer_only"]
        - scores_by_condition["full_sensors"]
    )
    summary = {
        "development_split": "official train only",
        "fold_scheme": "participant-grouped",
        "folds": int(np.unique(assignments).size),
        "participants": int(np.unique(participants).size),
        "windows": int(labels.size),
        "seed": seed,
        "model": "fresh fold-local StandardScaler and LogisticRegression(max_iter=2000) per condition",
        "numpy_version": np.__version__,
        "scikit_learn_version": sklearn.__version__,
        "conditions": {
            condition: {
                "fold_macro_f1": [round(float(score), 12) for score in scores],
                "mean_macro_f1": round(float(scores.mean()), 12),
                "population_sd_macro_f1": round(float(scores.std()), 12),
            }
            for condition, scores in scores_by_condition.items()
        },
        "paired_accelerometer_minus_full": {
            "fold_macro_f1_delta": [round(float(delta), 12) for delta in deltas],
            "mean_macro_f1_delta": round(float(deltas.mean()), 12),
        },
    }
    (output_directory / SUMMARY_FILE).write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n"
    )
    verify_outputs(output_directory, labels, participants, assignments)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_directory", type=Path)
    parser.add_argument("output_directory", type=Path, nargs="?", default=Path("results"))
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    arguments = parser.parse_args()
    measured_summary = run(
        arguments.dataset_directory, arguments.output_directory, seed=arguments.seed
    )
    print(json.dumps(measured_summary, indent=2, sort_keys=True))
    print("Verified paired grouped OOF predictions and fold macro-F1 scores")
