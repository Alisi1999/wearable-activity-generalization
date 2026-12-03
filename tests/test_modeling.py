import unittest

import numpy as np

from modeling import cross_validated_predictions, fit_predict_fold


class FoldLocalModelTests(unittest.TestCase):
    def test_validation_outliers_do_not_change_training_scaler(self):
        features = np.array(
            [
                [0.0, 0.0],
                [2.0, 2.0],
                [0.0, 0.0],
                [2.0, 2.0],
                [1000.0, 2000.0],
                [3000.0, 4000.0],
            ]
        )
        labels = np.array([0, 1, 0, 1, 0, 1])
        validation_mask = np.array([False, False, False, False, True, True])

        model, predictions = fit_predict_fold(features, labels, validation_mask)

        np.testing.assert_allclose(
            model.named_steps["standardize"].mean_, features[~validation_mask].mean(0)
        )
        self.assertFalse(
            np.allclose(
                model.named_steps["standardize"].mean_, features.mean(axis=0)
            )
        )
        self.assertEqual(predictions.shape, (2,))

    def test_cross_validation_predicts_each_window_once(self):
        labels = np.tile([0, 1], 9)
        features = np.column_stack((labels, np.arange(labels.size) / labels.size))
        folds = np.tile([0, 1, 2], 6)

        predictions, scores, models = cross_validated_predictions(
            features, labels, folds
        )

        self.assertEqual(predictions.shape, labels.shape)
        self.assertEqual(scores.shape, (3,))
        self.assertEqual(len(models), 3)
        self.assertTrue(np.isfinite(scores).all())
        self.assertTrue(((0 <= scores) & (scores <= 1)).all())

    def test_empty_training_or_validation_partition_is_rejected(self):
        features = np.arange(12, dtype=float).reshape(6, 2)
        labels = np.tile([0, 1], 3)
        for validation_mask in (
            np.zeros(6, dtype=bool),
            np.ones(6, dtype=bool),
        ):
            with self.subTest(validation_windows=validation_mask.sum()):
                with self.assertRaisesRegex(ValueError, "both training and validation"):
                    fit_predict_fold(features, labels, validation_mask)
