import unittest

from preprocessing_pipeline import MeanImputer, StandardScaler, train_test_split


class PreprocessingPipelineTests(unittest.TestCase):
    def test_train_test_split_is_deterministic_and_disjoint(self):
        rows = [[float(i), float(i * 2)] for i in range(10)]
        targets = [float(i) for i in range(10)]

        x_train_a, x_test_a, y_train_a, y_test_a = train_test_split(rows, targets, 0.2, seed=7)
        x_train_b, x_test_b, y_train_b, y_test_b = train_test_split(rows, targets, 0.2, seed=7)

        self.assertEqual(x_train_a, x_train_b)
        self.assertEqual(x_test_a, x_test_b)
        self.assertEqual(len(x_train_a), 8)
        self.assertEqual(len(x_test_a), 2)
        self.assertEqual(sorted(y_train_a + y_test_a), targets)

    def test_mean_imputer_uses_training_stats_only(self):
        train_rows = [[10.0, None], [20.0, 4.0], [None, 6.0]]
        test_rows = [[None, None], [100.0, 100.0]]

        imputer = MeanImputer().fit(train_rows)
        self.assertEqual(imputer.means_, [15.0, 5.0])
        self.assertEqual(imputer.transform(test_rows), [[15.0, 5.0], [100.0, 100.0]])

    def test_standard_scaler_handles_constant_columns(self):
        train_rows = [[2.0, 5.0], [4.0, 5.0]]
        scaler = StandardScaler().fit(train_rows)
        scaled = scaler.transform(train_rows)
        self.assertEqual(scaled, [[-1.0, 0.0], [1.0, 0.0]])


if __name__ == "__main__":
    unittest.main()
