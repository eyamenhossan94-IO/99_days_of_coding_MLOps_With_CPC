import unittest

from bootstrap_eval import bootstrap_metric_ci


def accuracy(y_true, y_pred):
    return sum(1 for a, b in zip(y_true, y_pred) if a == b) / len(y_true)


class BootstrapEvalTests(unittest.TestCase):
    def test_bootstrap_ci_brackets_observed_accuracy(self):
        y_true = [1, 0, 1, 1, 0, 1, 0, 0, 1, 1]
        y_pred = [1, 0, 1, 0, 0, 1, 0, 1, 1, 1]
        mean_acc, low, high = bootstrap_metric_ci(y_true, y_pred, accuracy, n_bootstrap=200, seed=7)
        self.assertLessEqual(low, mean_acc)
        self.assertLessEqual(mean_acc, high)
        self.assertGreaterEqual(low, 0.0)
        self.assertLessEqual(high, 1.0)


if __name__ == "__main__":
    unittest.main()
