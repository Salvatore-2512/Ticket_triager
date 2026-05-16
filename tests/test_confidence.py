import unittest

from triage.confidence import estimate_classification
from triage.models import LabelSchema


class ConfidenceTests(unittest.TestCase):
    def setUp(self):
        self.schema = LabelSchema(
            [
                "billing",
                "verification",
                "login_access",
                "technical_issue",
                "account_closure",
                "feature_request",
                "other",
            ],
            ["low", "medium", "high"],
        )

    def test_clear_evidence_has_high_confidence(self):
        estimate = estimate_classification(
            "I cannot log in after resetting my password and it says invalid credentials.",
            self.schema,
        )
        self.assertEqual(estimate.category, "login_access")
        self.assertEqual(estimate.urgency, "high")
        self.assertGreaterEqual(estimate.confidence, 0.8)

    def test_fallback_has_low_confidence(self):
        estimate = estimate_classification("Where can I find beginner learning materials?", self.schema)
        self.assertEqual(estimate.category, "other")
        self.assertLess(estimate.confidence, 0.65)

    def test_bank_statement_context_prefers_verification(self):
        estimate = estimate_classification(
            "My proof of address document was rejected. Can I submit a bank statement instead?",
            self.schema,
        )
        self.assertEqual(estimate.category, "verification")
        self.assertGreaterEqual(estimate.confidence, 0.65)


if __name__ == "__main__":
    unittest.main()
