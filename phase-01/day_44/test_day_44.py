import unittest

from model_registry import ModelRegistry


class ModelRegistryTests(unittest.TestCase):
    def test_promotes_and_rolls_back_production_versions(self):
        reg = ModelRegistry()
        v1 = reg.register("churn", "run-1", {"f1": 0.82})
        v2 = reg.register("churn", "run-2", {"f1": 0.88})

        reg.transition_stage("churn", v1.version, "Production")
        self.assertEqual(reg.get_production("churn").version, 1)

        reg.transition_stage("churn", v2.version, "Production")
        self.assertEqual(reg.get_production("churn").version, 2)
        self.assertEqual(v1.stage, "Archived")

        reg.transition_stage("churn", v1.version, "Production")
        self.assertEqual(reg.get_production("churn").version, 1)
        self.assertEqual(v2.stage, "Archived")


if __name__ == "__main__":
    unittest.main()
