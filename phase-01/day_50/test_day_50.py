import unittest

from batch_inference import run_batch_inference


class BatchInferenceTests(unittest.TestCase):
    def test_isolates_invalid_records_while_scoring_valid_chunks(self):
        records = [{"x": 2}, {"x": "bad"}, {"x": 5}, {"x": 7}]

        def score(row):
            if not isinstance(row["x"], (int, float)):
                raise ValueError("x must be numeric")
            return row["x"] * 10

        report = run_batch_inference(records, score, chunk_size=2)
        self.assertEqual(report["total"], 4)
        self.assertEqual(report["succeeded"], 3)
        self.assertEqual(report["failed"], 1)
        self.assertEqual(report["failures"][0]["index"], 1)


if __name__ == "__main__":
    unittest.main()
