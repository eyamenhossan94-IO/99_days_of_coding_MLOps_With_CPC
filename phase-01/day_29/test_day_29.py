import unittest

from regularized_regression import RegularizedLinearRegression


class RegularizedRegressionTests(unittest.TestCase):
    def test_l2_shrinks_weights_and_l1_encourages_sparsity(self):
        x = [[1.0, 0.0], [2.0, 0.0], [3.0, 0.0], [4.0, 0.0]]
        y = [2.0, 4.0, 6.0, 8.0]

        low_reg = RegularizedLinearRegression("l2", alpha=0.0).fit(x, y)
        high_reg = RegularizedLinearRegression("l2", alpha=2.0).fit(x, y)
        self.assertLess(abs(high_reg.weights_[0]), abs(low_reg.weights_[0]))

        lasso = RegularizedLinearRegression("l1", alpha=0.5).fit(x, y)
        self.assertAlmostEqual(lasso.weights_[1], 0.0, places=2)


if __name__ == "__main__":
    unittest.main()
