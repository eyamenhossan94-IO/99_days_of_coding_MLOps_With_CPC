import unittest

from logistic_regression import LogisticRegressionGD, sigmoid


class LogisticRegressionTests(unittest.TestCase):
    def test_sigmoid_stability_and_binary_separation(self):
        self.assertGreater(sigmoid(1000), 0.999)
        self.assertLess(sigmoid(-1000), 0.001)

        x = [[-2.0], [-1.0], [1.0], [2.0]]
        y = [0, 0, 1, 1]
        clf = LogisticRegressionGD().fit(x, y)
        self.assertEqual(clf.predict([[-1.5], [1.5]]), [0, 1])


if __name__ == "__main__":
    unittest.main()
