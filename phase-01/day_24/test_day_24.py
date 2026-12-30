import unittest

from categorical_encoding import OneHotEncoder, OrdinalEncoder


class CategoricalEncodingTests(unittest.TestCase):
    def test_one_hot_encoder_handles_known_and_unknown_categories(self):
        train = [["red", "S"], ["blue", "M"], ["red", "L"]]
        enc = OneHotEncoder(handle_unknown="ignore").fit(train)
        self.assertEqual(enc.categories_, [["blue", "red"], ["L", "M", "S"]])
        self.assertEqual(enc.transform([["red", "M"], ["green", "XL"]]), [
            [0, 1, 0, 1, 0],
            [0, 0, 0, 0, 0],
        ])

        strict = OneHotEncoder(handle_unknown="error").fit(train)
        with self.assertRaises(ValueError):
            strict.transform([["green", "S"]])

    def test_ordinal_encoder_preserves_explicit_order(self):
        enc = OrdinalEncoder(unknown_value=-1).fit([["low", "medium", "high"]])
        self.assertEqual(
            enc.transform([["low"], ["high"], ["urgent"]]),
            [[0], [2], [-1]],
        )


if __name__ == "__main__":
    unittest.main()
