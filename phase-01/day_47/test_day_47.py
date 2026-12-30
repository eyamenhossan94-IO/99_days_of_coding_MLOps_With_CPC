import unittest

from latency_monitor import LatencyMonitor


class LatencyMonitorTests(unittest.TestCase):
    def test_computes_percentiles_and_error_rate(self):
        mon = LatencyMonitor()
        for ms in [10, 12, 15, 20, 25, 30, 40, 50, 80, 120]:
            mon.record(ms, success=(ms != 120))
        stats = mon.summary()
        self.assertEqual(stats["count"], 10)
        self.assertAlmostEqual(stats["error_rate"], 0.1)
        self.assertGreater(stats["p95_ms"], stats["p50_ms"])
        self.assertGreaterEqual(stats["p99_ms"], stats["p95_ms"])


if __name__ == "__main__":
    unittest.main()
