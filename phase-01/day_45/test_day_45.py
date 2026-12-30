import unittest

from feature_store import FeatureStore


class FeatureStoreTests(unittest.TestCase):
    def test_online_ttl_and_point_in_time_offline_lookup(self):
        store = FeatureStore(ttl_seconds=60.0)
        store.materialize("u1", {"orders_7d": 2}, timestamp=100.0)
        store.materialize("u1", {"orders_7d": 5}, timestamp=200.0)

        self.assertEqual(store.get_historical_features("u1", as_of=150.0), {"orders_7d": 2})
        self.assertEqual(store.get_online_features("u1", now=230.0), {"orders_7d": 5})
        self.assertIsNone(store.get_online_features("u1", now=300.0))


if __name__ == "__main__":
    unittest.main()
