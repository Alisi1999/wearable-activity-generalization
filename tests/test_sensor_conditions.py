import unittest

import numpy as np

from run_validation import cross_validate_sensor_condition, features_for_condition


class SensorConditionTests(unittest.TestCase):
    def setUp(self):
        self.labels = np.tile([0, 1], 9)
        self.folds = np.tile([0, 1, 2], 6)
        self.signals = np.zeros((self.labels.size, 128, 6), dtype=float)
        self.signals[:, :, :3] = np.arange(self.labels.size)[:, None, None] / 100
        self.signals[:, :, 3] = self.labels[:, None] * 10

    def test_accelerometer_only_features_are_created_from_zeroed_gyro(self):
        features = features_for_condition(self.signals, "accelerometer_only")

        np.testing.assert_array_equal(features[:, 3:6], 0)
        np.testing.assert_array_equal(features[:, 9:12], 0)
        np.testing.assert_array_equal(
            features[:, [0, 1, 2, 6, 7, 8]],
            features_for_condition(self.signals, "full_sensors")[
                :, [0, 1, 2, 6, 7, 8]
            ],
        )

    def test_accelerometer_condition_refits_independent_fold_models(self):
        _, _, full_models = cross_validate_sensor_condition(
            self.signals, self.labels, self.folds, "full_sensors"
        )
        predictions, scores, accelerometer_models = cross_validate_sensor_condition(
            self.signals, self.labels, self.folds, "accelerometer_only"
        )

        self.assertEqual(predictions.shape, self.labels.shape)
        self.assertTrue(np.isfinite(scores).all())
        self.assertEqual(len(full_models), len(accelerometer_models))
        for full_model, accelerometer_model in zip(full_models, accelerometer_models):
            self.assertIsNot(full_model, accelerometer_model)
            self.assertIsNot(
                full_model.named_steps["standardize"],
                accelerometer_model.named_steps["standardize"],
            )
            self.assertIsNot(
                full_model.named_steps["classifier"],
                accelerometer_model.named_steps["classifier"],
            )
            gyro_columns = [3, 4, 5, 9, 10, 11]
            np.testing.assert_array_equal(
                accelerometer_model.named_steps["classifier"].coef_[
                    :, gyro_columns
                ],
                0,
            )

    def test_unknown_condition_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "condition must be one of"):
            features_for_condition(self.signals, "gyro_only")
