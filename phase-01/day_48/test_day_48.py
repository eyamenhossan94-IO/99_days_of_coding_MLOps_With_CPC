import unittest

from deployment_router import DeploymentRouter


class DeploymentRouterTests(unittest.TestCase):
    def test_deterministic_canary_bucket_and_shadow_routing(self):
        router = DeploymentRouter("v1", "v2", canary_percent=20, shadow_enabled=True)
        first = router.route("user-123")
        second = router.route("user-123")
        self.assertEqual(first, second)

        canary_hits = sum(1 for i in range(500) if router.route(f"req-{i}")["primary"] == "v2")
        self.assertTrue(60 <= canary_hits <= 140)

        zero_canary = DeploymentRouter("v1", "v2", canary_percent=0, shadow_enabled=True)
        decision = zero_canary.route("req-1")
        self.assertEqual(decision["primary"], "v1")
        self.assertEqual(decision["shadow"], "v2")


if __name__ == "__main__":
    unittest.main()
