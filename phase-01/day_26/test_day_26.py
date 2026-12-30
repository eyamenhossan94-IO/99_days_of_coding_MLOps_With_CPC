import unittest

from feature_selection import VarianceSelector, find_redundant_columns, pearson_correlation


class FeatureSelectionTests(unittest.TestCase):
    def test_variance_selector_drops_constant_columns(self):
        rows = [[1.0, 5.0, 10.0], [2.0, 5.0, 20.0], [3.0, 5.0, 30.0]]
        selector = VarianceSelector(threshold=0.0).fit(rows)
        self.assertEqual(selector.keep_indices_, [0, 2])
        self.assertEqual(selector.transform(rows), [[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]])

    def test_correlation_and_redundant_column_detection(self):
        rows = [[1.0, 2.0, 9.0], [2.0, 4.0, 3.0], [3.0, 6.0, 7.0]]
        self.assertAlmostEqual(pearson_correlation([1, 2, 3], [2, 4, 6]), 1.0)
        self.assertEqual(find_redundant_columns(rows, max_abs_corr=0.95), [1])


if __name__ == "__main__":
    unittest.main()
