import unittest

from mlops_pipeline import MiniMLOpsPipeline


class MiniMLOpsPipelineTests(unittest.TestCase):
    def test_trains_gates_and_promotes_valid_pipeline(self):
        train_x = [
            {"tenure": 1.0, "tickets": 8.0},
            {"tenure": 2.0, "tickets": 7.0},
            {"tenure": 24.0, "tickets": 1.0},
            {"tenure": 36.0, "tickets": 0.0},
        ]
        train_y = [1, 1, 0, 0]
        eval_x = [{"tenure": 1.5, "tickets": 6.0}, {"tenure": 30.0, "tickets": 1.0}]
        eval_y = [1, 0]

        pipe = MiniMLOpsPipeline(["tenure", "tickets"], min_accuracy=0.9)
        summary = pipe.run(train_x, train_y, eval_x, eval_y)

        self.assertTrue(summary["promoted"])
        self.assertEqual(summary["eval_accuracy"], 1.0)
        self.assertEqual(len(summary["dataset_version"]), 12)
        self.assertEqual(pipe.predict(eval_x), [1, 0])

        with self.assertRaises(ValueError):
            pipe.predict([{"tenure": 5.0}])


if __name__ == "__main__":
    unittest.main()
