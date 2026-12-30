from pathlib import Path
import tempfile
import unittest

from experiment_tracker import ExperimentRun, ExperimentTracker


class ExperimentTrackerTests(unittest.TestCase):
    def test_persists_runs_and_finds_best_metric(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "runs.json"
            tracker = ExperimentTracker(db)
            tracker.log_run(ExperimentRun("r1", "churn", {"lr": 0.1}, {"f1": 0.81}))
            tracker.log_run(ExperimentRun("r2", "churn", {"lr": 0.05}, {"f1": 0.87}))

            reloaded = ExperimentTracker(db)
            best = reloaded.best_run("f1", maximize=True)
            self.assertIsNotNone(best)
            self.assertEqual(best.run_id, "r2")


if __name__ == "__main__":
    unittest.main()
