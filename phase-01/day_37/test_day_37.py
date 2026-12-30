import unittest

from roc_pr_curves import best_f1_threshold, roc_auc_score


class RocPrCurvesTests(unittest.TestCase):
    def test_perfect_and_imperfect_roc_auc_and_threshold(self):
        y_true = [0, 0, 1, 1]
        perfect = [0.1, 0.2, 0.8, 0.9]
        self.assertAlmostEqual(roc_auc_score(y_true, perfect), 1.0)

        thresh, f1 = best_f1_threshold(y_true, perfect)
        self.assertEqual(thresh, 0.8)
        self.assertAlmostEqual(f1, 1.0)

        mixed = [0.1, 0.7, 0.4, 0.9]
        self.assertAlmostEqual(roc_auc_score(y_true, mixed), 0.75)


if __name__ == "__main__":
    unittest.main()
