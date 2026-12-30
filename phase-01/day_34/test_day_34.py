import unittest

from kmeans_clustering import KMeans


class KMeansTests(unittest.TestCase):
    def test_separates_distinct_clusters_and_computes_inertia(self):
        points = [
            [0.0, 0.0], [0.2, 0.1], [0.1, 0.3],
            [10.0, 10.0], [10.2, 9.8], [9.9, 10.1],
        ]
        km = KMeans(n_clusters=2, seed=0).fit(points)
        preds = km.predict([[0.05, 0.05], [10.05, 9.95]])
        self.assertNotEqual(preds[0], preds[1])
        self.assertLess(km.inertia_, 1.0)


if __name__ == "__main__":
    unittest.main()
