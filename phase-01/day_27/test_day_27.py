import unittest

from cross_validation import kfold_indices, stratified_kfold_indices


class CrossValidationTests(unittest.TestCase):
    def test_kfold_covers_all_samples_without_overlap(self):
        splits = kfold_indices(10, n_splits=5, seed=1)
        self.assertEqual(len(splits), 5)
        seen_val = []
        for train, val in splits:
            self.assertEqual(len(val), 2)
            self.assertEqual(len(train), 8)
            self.assertEqual(set(train) & set(val), set())
            seen_val.extend(val)
        self.assertEqual(sorted(seen_val), list(range(10)))

    def test_stratified_kfold_preserves_class_ratios(self):
        labels = [0] * 8 + [1] * 4
        splits = stratified_kfold_indices(labels, n_splits=4, seed=2)
        for _, val in splits:
            ones = sum(1 for i in val if labels[i] == 1)
            zeros = sum(1 for i in val if labels[i] == 0)
            self.assertEqual((zeros, ones), (2, 1))


if __name__ == "__main__":
    unittest.main()
