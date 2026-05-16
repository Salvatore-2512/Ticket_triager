import unittest

from triage.classification import parse_classification
from triage.models import LabelSchema


class ValidationTests(unittest.TestCase):
    def setUp(self):
        self.schema = LabelSchema(["billing", "other"], ["low", "medium", "high"])

    def test_parse_valid_classification(self):
        raw = '{"category":"billing","urgency":"high","confidence":0.8,"reasoning_summary":"Funds issue.","needs_human_review":false}'
        classification, error, method = parse_classification(raw, self.schema)
        self.assertIsNone(error)
        self.assertEqual(method, "json.loads")
        self.assertEqual(classification.category, "billing")

    def test_extracts_json_from_noisy_output(self):
        raw = 'Here is the JSON: {"category":"other","urgency":"low","confidence":0.5,"reasoning_summary":"Unclear.","needs_human_review":true}'
        classification, error, method = parse_classification(raw, self.schema)
        self.assertIsNone(error)
        self.assertEqual(method, "json_object_extraction")
        self.assertEqual(classification.category, "other")

    def test_rejects_invalid_label(self):
        raw = '{"category":"unknown","urgency":"high","confidence":0.8,"reasoning_summary":"Bad label.","needs_human_review":false}'
        classification, error, method = parse_classification(raw, self.schema)
        self.assertIsNone(classification)
        self.assertIn("invalid category", error)


if __name__ == "__main__":
    unittest.main()
