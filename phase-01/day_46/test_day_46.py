import unittest

from drift_detector import classify_drift, compute_psi


class DriftDetectorTests(unittest.TestCase):
    def test_detects_stable_vs_shifted_distributions(self):
        baseline = [float(i) for i in range(100)]
        same = [float(i) for i in range(100)]
        shifted = [float(i + 80) for i in range(100)]

        psi_same = compute_psi(baseline, same, n_bins=5)
        psi_shifted = compute_psi(baseline, shifted, n_bins=5)

        self.assertEqual(classify_drift(psi_same), "stable")
        self.assertEqual(classify_drift(psi_shifted), "significant_drift")


if __name__ == "__main__":
    unittest.main()
