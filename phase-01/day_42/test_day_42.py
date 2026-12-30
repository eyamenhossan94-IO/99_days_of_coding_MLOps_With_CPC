import unittest

from dataset_versioning import compute_dataset_fingerprint, create_dataset_manifest


class DatasetVersioningTests(unittest.TestCase):
    def test_canonical_fingerprint_is_key_order_invariant(self):
        a = [{"b": 2, "a": 1}, {"a": 3, "b": 4}]
        b = [{"a": 1, "b": 2}, {"b": 4, "a": 3}]
        self.assertEqual(compute_dataset_fingerprint(a), compute_dataset_fingerprint(b))

        manifest = create_dataset_manifest("churn_train", a)
        self.assertEqual(manifest["row_count"], 2)
        self.assertEqual(manifest["columns"], ["a", "b"])
        self.assertEqual(len(manifest["version"]), 12)


if __name__ == "__main__":
    unittest.main()
