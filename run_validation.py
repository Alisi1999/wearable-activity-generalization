"""Run and verify random-window and participant-grouped training validation."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import sklearn
from sklearn.metrics import f1_score

from features import window_features, zero_gyroscope
from folds import DEFAULT_SEED, SCHEMES, make_fold_assignments
from inspect_data import load_split
from modeling import cross_validated_predictions

SENSOR_CONDITIONS = ("full_sensors", "accelerometer_only")


def features_for_condition(signals, condition):
    """Extract features after applying the requested sensor transformation."""
    if condition not in SENSOR_CONDITIONS:
        raise ValueError(f"condition must be one of {SENSOR_CONDITIONS}")
    if condition == "accelerometer_only":
        signals = zero_gyroscope(signals)
    return window_features(signals)


def cross_validate_sensor_condition(
    signals, labels, fold_assignments, condition, seed=DEFAULT_SEED
):
    """Fit fresh fold-local pipelines for one independently evaluated condition."""
    features = features_for_condition(signals, condition)
    return cross_validated_predictions(
        features, labels, fold_assignments, seed=seed
    )


def write_predictions(path, records):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=(
                "scheme",
                "window_index",
                "participant",
                "label",
                "fold",
                "prediction",
            ),
        )
        writer.writeheader()
        writer.writerows(records)


def write_scores(path, records):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=("scheme", "fold", "windows", "macro_f1")
        )
        writer.writeheader()
        writer.writerows(records)


def verify_outputs(output_directory, labels, participants, seed=DEFAULT_SEED):
    """Reload artifacts and reproduce assignments and fold scores."""
    with (output_directory / "oof_predictions.csv").open(newline="") as handle:
        prediction_rows = list(csv.DictReader(handle))
    with (output_directory / "fold_scores.csv").open(newline="") as handle:
        score_rows = list(csv.DictReader(handle))

    expected_indices = np.arange(labels.size)
    for scheme in SCHEMES:
        rows = [row for row in prediction_rows if row["scheme"] == scheme]
        rows.sort(key=lambda row: int(row["window_index"]))
        if len(rows) != labels.size:
            raise RuntimeError(f"{scheme} does not contain one row per training window")

        indices = np.array([int(row["window_index"]) for row in rows])
        saved_participants = np.array([int(row["participant"]) for row in rows])
        saved_labels = np.array([int(row["label"]) for row in rows])
        saved_folds = np.array([int(row["fold"]) for row in rows])
        saved_predictions = np.array([int(row["prediction"]) for row in rows])
        np.testing.assert_array_equal(indices, expected_indices)
        np.testing.assert_array_equal(saved_participants, participants)
        np.testing.assert_array_equal(saved_labels, labels)
        np.testing.assert_array_equal(
            saved_folds,
            make_fold_assignments(labels, participants, scheme, seed=seed),
        )
        if not np.isin(saved_predictions, np.unique(labels)).all():
            raise RuntimeError(f"{scheme} contains an unknown predicted class")

        if scheme == "grouped":
            for participant in np.unique(participants):
                if np.unique(saved_folds[participants == participant]).size != 1:
                    raise RuntimeError("a participant spans saved grouped folds")

        for fold in np.unique(saved_folds):
            mask = saved_folds == fold
            measured = f1_score(
                saved_labels[mask], saved_predictions[mask], average="macro"
            )
            matching_scores = [
                row
                for row in score_rows
                if row["scheme"] == scheme and int(row["fold"]) == fold
            ]
            if len(matching_scores) != 1:
                raise RuntimeError(f"missing or duplicate score for {scheme} fold {fold}")
            saved = matching_scores[0]
            if int(saved["windows"]) != int(mask.sum()):
                raise RuntimeError(f"wrong window count for {scheme} fold {fold}")
            if not np.isclose(float(saved["macro_f1"]), measured, atol=1e-12):
                raise RuntimeError(f"score mismatch for {scheme} fold {fold}")

    if len(prediction_rows) != labels.size * len(SCHEMES):
        raise RuntimeError("prediction file contains unexpected schemes or rows")
    if len(score_rows) != 5 * len(SCHEMES):
        raise RuntimeError("score file must contain five rows per scheme")


def run(dataset_directory, output_directory, seed=DEFAULT_SEED):
    signals, labels, participants = load_split(dataset_directory, "train")
    features = window_features(signals)
    output_directory.mkdir(parents=True, exist_ok=True)
    prediction_records = []
    score_records = []
    summary = {
        "development_split": "official train only",
        "windows": int(labels.size),
        "participants": int(np.unique(participants).size),
        "seed": seed,
        "features": "six channel means and six population standard deviations",
        "model": "fold-local StandardScaler and LogisticRegression(max_iter=2000)",
        "numpy_version": np.__version__,
        "scikit_learn_version": sklearn.__version__,
        "schemes": {},
    }

    for scheme in SCHEMES:
        assignments = make_fold_assignments(
            labels, participants, scheme, seed=seed
        )
        predictions, scores, _ = cross_validated_predictions(
            features, labels, assignments, seed=seed
        )
        for index in range(labels.size):
            prediction_records.append(
                {
                    "scheme": scheme,
                    "window_index": index,
                    "participant": int(participants[index]),
                    "label": int(labels[index]),
                    "fold": int(assignments[index]),
                    "prediction": int(predictions[index]),
                }
            )
        for fold, score in enumerate(scores):
            score_records.append(
                {
                    "scheme": scheme,
                    "fold": fold,
                    "windows": int(np.sum(assignments == fold)),
                    "macro_f1": f"{score:.12f}",
                }
            )
        summary["schemes"][scheme] = {
            "fold_macro_f1": [round(float(score), 12) for score in scores],
            "mean_macro_f1": round(float(scores.mean()), 12),
            "population_sd_macro_f1": round(float(scores.std()), 12),
        }

    write_predictions(output_directory / "oof_predictions.csv", prediction_records)
    write_scores(output_directory / "fold_scores.csv", score_records)
    (output_directory / "validation_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n"
    )
    verify_outputs(output_directory, labels, participants, seed=seed)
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
    print(json.dumps(measured_summary["schemes"], indent=2, sort_keys=True))
    print("Verified saved OOF predictions, fold assignments, and macro-F1 scores")
