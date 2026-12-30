import unittest

from schema_validator import ColumnRule, validate_records


class SchemaValidatorTests(unittest.TestCase):
    def test_validates_types_ranges_and_enums(self):
        rules = [
            ColumnRule("age", int, min_value=0, max_value=120),
            ColumnRule("score", float, min_value=0.0, max_value=1.0),
            ColumnRule("segment", str, allowed_values=("free", "pro")),
        ]
        self.assertEqual(
            validate_records([{"age": 25, "score": 0.9, "segment": "pro"}], rules),
            [],
        )
        errors = validate_records([{"age": -1, "score": 1, "segment": "vip"}], rules)
        self.assertEqual(len(errors), 2)


if __name__ == "__main__":
    unittest.main()
