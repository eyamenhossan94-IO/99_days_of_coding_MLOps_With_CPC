import unittest

from evaluation_metrics import (
    classification_report_binary,
    confusion_matrix_binary,
    mean_absolute_error,
    r2_score,
    root_mean_squared_error,
)


class EvaluationMetricsTests(unittest.TestCase):
    def test_regression_metrics(self):
        y_true = [3.0, -0.5, 2.0, 7.0]
        y_pred = [2.5, 0.0, 2.0, 8.0]

        self.assertAlmostEqual(mean_absolute_error(y_true, y_pred), 0.5)
        self.assertAlmostEqual(root_mean_squared_error(y_true, y_pred), 0.6123724356957945)
        self.assertAlmostEqual(r2_score(y_true, y_pred), 0.9486081370449679)

    def test_binary_classification_metrics(self):
        y_true = [1, 1, 0, 0, 1, 0]
        y_pred = [1, 0, 0, 1, 1, 0]

        cm = confusion_matrix_binary(y_true, y_pred)
        self.assertEqual(cm, {"tp": 2, "fp": 1, "tn": 2, "fn": 1})

        report = classification_report_binary(y_true, y_pred)
        self.assertAlmostEqual(report["accuracy"], 4 / 6)
        self.assertAlmostEqual(report["precision"], 2 / 3)
        self.assertAlmostEqual(report["recall"], 2 / 3)
        self.assertAlmostEqual(report["f1"], 2 / 3)


if __name__ == "__main__":
    unittest.main()
