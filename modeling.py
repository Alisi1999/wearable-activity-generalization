"""Leakage-safe fold-local standardization and logistic regression."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

DEFAULT_SEED = 20261203


def _validated_inputs(features, labels, validation_mask):
    features = np.asarray(features)
    labels = np.asarray(labels)
    validation_mask = np.asarray(validation_mask)
    if features.ndim != 2 or labels.ndim != 1:
        raise ValueError("features must be two-dimensional and labels one-dimensional")
    if features.shape[0] != labels.shape[0]:
        raise ValueError("features and labels must contain the same windows")
    if validation_mask.dtype != bool or validation_mask.shape != labels.shape:
        raise ValueError("validation_mask must be boolean with one value per window")
    if not validation_mask.any() or validation_mask.all():
        raise ValueError("each fold needs both training and validation windows")
    if not np.isfinite(features).all():
        raise ValueError("features must be finite")
    return features, labels, validation_mask


def fit_predict_fold(features, labels, validation_mask, seed=DEFAULT_SEED):
    """Fit preprocessing and classifier on one fold's training windows only."""
    features, labels, validation_mask = _validated_inputs(
        features, labels, validation_mask
    )
    training_mask = ~validation_mask
    if np.unique(labels[training_mask]).size < 2:
        raise ValueError("fold training data must contain at least two classes")

    model = Pipeline(
        [
            ("standardize", StandardScaler()),
            (
                "classifier",
                LogisticRegression(max_iter=2000, random_state=seed),
            ),
        ]
    )
    model.fit(features[training_mask], labels[training_mask])
    predictions = model.predict(features[validation_mask])
    return model, predictions


def cross_validated_predictions(features, labels, fold_assignments, seed=DEFAULT_SEED):
    """Return OOF predictions, fold macro-F1 values, and fitted fold pipelines."""
    labels = np.asarray(labels)
    fold_assignments = np.asarray(fold_assignments)
    if fold_assignments.shape != labels.shape or fold_assignments.ndim != 1:
        raise ValueError("fold_assignments must have one value per label")
    folds = np.unique(fold_assignments)
    if folds.size < 2 or np.any(folds < 0):
        raise ValueError("at least two nonnegative folds are required")

    predictions = np.empty_like(labels)
    scores = np.empty(folds.size, dtype=float)
    models = []
    for position, fold in enumerate(folds):
        validation_mask = fold_assignments == fold
        model, fold_predictions = fit_predict_fold(
            features, labels, validation_mask, seed=seed
        )
        predictions[validation_mask] = fold_predictions
        scores[position] = f1_score(
            labels[validation_mask], fold_predictions, average="macro"
        )
        models.append(model)
    return predictions, scores, models
