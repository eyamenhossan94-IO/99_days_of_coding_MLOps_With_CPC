import unittest

from hyperparameter_search import expand_param_grid, grid_search, random_search


class HyperparameterSearchTests(unittest.TestCase):
    def test_grid_and_random_search_find_optimal_params(self):
        grid = {"lr": [0.01, 0.1, 0.5], "depth": [2, 4]}
        self.assertEqual(len(expand_param_grid(grid)), 6)

        def scorer(params):
            return -((params["lr"] - 0.1) ** 2 + (params["depth"] - 4) ** 2)

        best_p, best_s, results = grid_search(grid, scorer)
        self.assertEqual(best_p, {"lr": 0.1, "depth": 4})
        self.assertEqual(best_s, 0.0)
        self.assertEqual(len(results), 6)

        rand_p, rand_s = random_search(grid, scorer, n_iter=6, seed=1)
        self.assertEqual(rand_p, {"lr": 0.1, "depth": 4})
        self.assertEqual(rand_s, 0.0)


if __name__ == "__main__":
    unittest.main()
