import unittest

from outlier_detection import clip_to_bounds, iqr_bounds, zscore_outlier_indices


class OutlierDetectionTests(unittest.TestCase):
    def test_iqr_bounds_and_clipping(self):
        data = [10, 12, 13, 14, 15, 16, 18, 100]
        lower, upper = iqr_bounds(data, factor=1.5)
        self.assertLess(upper, 100)
        clipped = clip_to_bounds(data, lower, upper)
        self.assertEqual(clipped[-1], upper)

    def test_zscore_outliers_and_constant_series(self):
        series = [10.0] * 20 + [100.0]
        self.assertEqual(zscore_outlier_indices(series, threshold=2.5), [20])
        self.assertEqual(zscore_outlier_indices([5.0, 5.0, 5.0]), [])


if __name__ == "__main__":
    unittest.main()
