import unittest

from pca_projection import FirstPrincipalComponent


class PCATests(unittest.TestCase):
    def test_recovers_diagonal_variance_axis(self):
        rows = [[1.0, 1.0], [2.0, 2.0], [3.0, 3.0], [4.0, 4.0]]
        pca = FirstPrincipalComponent().fit(rows)
        self.assertAlmostEqual(pca.explained_variance_ratio_, 1.0, places=5)
        self.assertAlmostEqual(abs(pca.component_[0]), abs(pca.component_[1]), places=5)
        projected = pca.transform(rows)
        self.assertLess(projected[0], projected[-1])


if __name__ == "__main__":
    unittest.main()
