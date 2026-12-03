import unittest

import numpy as np

from folds import make_fold_assignments


class FoldAssignmentTests(unittest.TestCase):
    def setUp(self):
        self.participants = np.repeat(np.arange(1, 11), 12)
        self.labels = np.tile(np.repeat([1, 2, 3], 4), 10)

    def test_both_schemes_are_reproducible_and_cover_every_window(self):
        for scheme in ("random", "grouped"):
            with self.subTest(scheme=scheme):
                first = make_fold_assignments(
                    self.labels, self.participants, scheme, seed=41
                )
                second = make_fold_assignments(
                    self.labels, self.participants, scheme, seed=41
                )
                changed_seed = make_fold_assignments(
                    self.labels, self.participants, scheme, seed=42
                )

                np.testing.assert_array_equal(first, second)
                self.assertFalse(np.array_equal(first, changed_seed))
                np.testing.assert_array_equal(np.unique(first), np.arange(5))
                self.assertEqual(first.shape, self.labels.shape)

    def test_grouped_folds_never_split_a_participant(self):
        assignments = make_fold_assignments(
            self.labels, self.participants, "grouped", seed=41
        )

        for participant in np.unique(self.participants):
            participant_folds = np.unique(
                assignments[self.participants == participant]
            )
            self.assertEqual(participant_folds.size, 1)

    def test_grouped_folds_require_enough_participants(self):
        with self.assertRaisesRegex(ValueError, "at least one participant per fold"):
            make_fold_assignments(
                self.labels[:36], self.participants[:36], "grouped", n_splits=5
            )
