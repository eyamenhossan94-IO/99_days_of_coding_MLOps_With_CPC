import unittest

from time_series_features import create_lag_features, rolling_mean


class TimeSeriesFeaturesTests(unittest.TestCase):
    def test_lag_and_rolling_mean_features(self):
        series = [10.0, 20.0, 30.0, 40.0]
        lags = create_lag_features(series, lags=[1, 2])
        self.assertIsNone(lags[0]["lag_1"])
        self.assertEqual(lags[2]["lag_1"], 20.0)
        self.assertEqual(lags[2]["lag_2"], 10.0)
        self.assertEqual(rolling_mean(series, window=2), [None, 15.0, 25.0, 35.0])


if __name__ == "__main__":
    unittest.main()
