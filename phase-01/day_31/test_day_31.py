import unittest

from knn_model import KNNModel


class KNNTests(unittest.TestCase):
    def test_knn_classification_and_regression(self):
        x = [[0.0, 0.0], [0.2, 0.1], [5.0, 5.0], [5.2, 4.9]]
        clf = KNNModel(k=2, task="classification").fit(x, ["A", "A", "B", "B"])
        self.assertEqual(clf.predict([[0.1, 0.2], [5.1, 5.1]]), ["A", "B"])

        reg = KNNModel(k=2, task="regression").fit([[1.0], [2.0], [10.0]], [10.0, 20.0, 100.0])
        self.assertAlmostEqual(reg.predict([[1.5]])[0], 15.0)


if __name__ == "__main__":
    unittest.main()
