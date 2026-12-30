import unittest

from retraining_policy import RetrainingPolicy


class RetrainingPolicyTests(unittest.TestCase):
    def test_triggers_on_drift_or_metric_decay_and_respects_cooldown(self):
        policy = RetrainingPolicy(max_psi=0.25, min_metric=0.80, max_age_days=30, cooldown_days=3)

        healthy = policy.evaluate(psi=0.05, live_metric=0.88, model_age_days=10, days_since_last_attempt=7)
        self.assertFalse(healthy["should_retrain"])

        drifted = policy.evaluate(psi=0.31, live_metric=0.85, model_age_days=10, days_since_last_attempt=7)
        self.assertTrue(drifted["should_retrain"])
        self.assertIn("psi_exceeded:0.310", drifted["reasons"])

        cooled = policy.evaluate(psi=0.40, live_metric=0.60, model_age_days=45, days_since_last_attempt=1)
        self.assertFalse(cooled["should_retrain"])
        self.assertEqual(cooled["reasons"], ["cooldown_active"])


if __name__ == "__main__":
    unittest.main()
