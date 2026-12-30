import unittest

from prediction_cache import PredictionCache


class PredictionCacheTests(unittest.TestCase):
    def test_lru_eviction_and_ttl_expiration(self):
        cache = PredictionCache(max_size=2, ttl_seconds=10.0)
        k1 = cache.make_key("v1", {"x": 1})
        k2 = cache.make_key("v1", {"x": 2})
        k3 = cache.make_key("v1", {"x": 3})

        cache.set(k1, 0.2, now=0.0)
        cache.set(k2, 0.8, now=1.0)
        self.assertEqual(cache.get(k1, now=2.0), 0.2)  # refreshes k1
        cache.set(k3, 0.5, now=3.0)  # evicts k2 (least recently used)

        self.assertIsNone(cache.get(k2, now=4.0))
        self.assertEqual(cache.get(k3, now=4.0), 0.5)
        self.assertIsNone(cache.get(k1, now=15.0))  # expired


if __name__ == "__main__":
    unittest.main()
