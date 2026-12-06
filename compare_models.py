"""Compare development models and simulate sensor failure on held-out participants."""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupKFold
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, f1_score

from features import window_features, zero_gyroscope
from folds import DEFAULT_SEED, make_fold_assignments
from inspect_data import load_split
from modeling import fit_predict_fold


def evaluate(root):
    signals, labels, people = load_split(root, "train")
    features = window_features(signals)
    outage = window_features(zero_gyroscope(signals))
    classes = np.unique(labels)
    runs = []
    for seed in range(DEFAULT_SEED, DEFAULT_SEED + 3):
        assignments = make_fold_assignments(labels, people, "grouped", seed=seed)
        scheme = "stratified grouped"
        if seed != DEFAULT_SEED:
            scheme = "shuffled grouped"
            splitter = GroupKFold(n_splits=5, shuffle=True, random_state=seed)
            for fold, (_, valid_indices) in enumerate(splitter.split(features, labels, people)):
                assignments[valid_indices] = fold
        predictions = {name: np.empty_like(labels) for name in
                       ("majority", "logistic", "forest", "gyro_outage")}
        for fold in np.unique(assignments):
            valid = assignments == fold
            model, intact_predictions = fit_predict_fold(features, labels, valid)
            predictions["logistic"][valid] = intact_predictions
            predictions["gyro_outage"][valid] = model.predict(outage[valid])
            for name, baseline in [
                ("majority", DummyClassifier(strategy="most_frequent")),
                ("forest", RandomForestClassifier(n_estimators=100, random_state=0, n_jobs=2)),
            ]:
                baseline.fit(features[~valid], labels[~valid])
                predictions[name][valid] = baseline.predict(features[valid])
        for name, pred in predictions.items():
            fold_scores = []
            for fold in np.unique(assignments):
                mask = assignments == fold
                fold_scores.append(f1_score(labels[mask], pred[mask], labels=classes, average="macro"))
            subject_scores = [f1_score(labels[people == p], pred[people == p], labels=classes,
                                       average="macro") for p in np.unique(people)]
            bootstrap = np.random.default_rng(42).choice(subject_scores, (5000, len(subject_scores)))
            interval = np.quantile(bootstrap.mean(axis=1), [.025, .975]).tolist()
            runs.append(dict(seed=seed, scheme=scheme, participant_mean_interval=interval, model=name, mean_fold_macro_f1=np.mean(fold_scores),
                             fold_scores=fold_scores, class_ids=classes.tolist(),
                             class_f1=f1_score(labels, pred, labels=classes, average=None).tolist(),
                             confusion_matrix=confusion_matrix(labels, pred, labels=classes).tolist()))
    return runs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.dataset), indent=2))
