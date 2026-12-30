import unittest

from decision_tree_metrics import find_best_split, gini_impurity, shannon_entropy


class DecisionTreeMetricsTests(unittest.TestCase):
    def test_purity_and_best_split(self):
        self.assertEqual(gini_impurity([1, 1, 1]), 0.0)
        self.assertAlmostEqual(shannon_entropy([0, 1]), 1.0)

        rows = [[1.0, 9.0], [2.0, 8.0], [8.0, 1.0], [9.0, 2.0]]
        labels = [0, 0, 1, 1]
        col, thresh, gain = find_best_split(rows, labels, criterion="gini")
        self.assertEqual(col, 0)
        self.assertEqual(thresh, 2.0)
        self.assertAlmostEqual(gain, 0.5)


if __name__ == "__main__":
    unittest.main()
