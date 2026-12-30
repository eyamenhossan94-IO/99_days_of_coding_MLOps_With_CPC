import unittest

from linear_regression import LinearRegressionGD


class LinearRegressionTests(unittest.TestCase):
    def test_learns_exact_linear_relationship(self):
        # y = 2*x1 - 3*x2 + 1
        x = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [2.0, 1.0], [3.0, 2.0]]
        y = [1.0, 3.0, -2.0, 2.0, 1.0]
        model = LinearRegressionGD(learning_rate=0.05, epochs=2500).fit(x, y)
        preds = model.predict([[4.0, 1.0]])
        self.assertAlmostEqual(preds[0], 6.0, places=2)


if __name__ == "__main__":
    unittest.main()
