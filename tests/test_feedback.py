import unittest

from triage.feedback import FeedbackMemory, FeedbackRecord, similarity
from triage.models import Classification


class FeedbackTests(unittest.TestCase):
    def test_exact_feedback_overrides_classification(self):
        memory = FeedbackMemory(
            [
                FeedbackRecord(
                    ticket_id="F1",
                    cleaned_text="My proof of address document was rejected. Can I submit a bank statement instead?",
                    correct_category="verification",
                    correct_urgency="medium",
                )
            ]
        )
        classification = Classification("billing", "medium", 0.84, "Matched billing terms.", False)
        adjusted, info = memory.apply("F1", "My proof of address document was rejected.", classification)

        self.assertTrue(info["feedback_applied"])
        self.assertEqual(adjusted.category, "verification")
        self.assertEqual(adjusted.urgency, "medium")
        self.assertGreaterEqual(adjusted.confidence, 0.9)

    def test_similarity_uses_meaningful_tokens(self):
        score = similarity(
            "proof of address document was rejected",
            "address document rejection and verification",
        )
        self.assertGreater(score, 0.0)

    def test_feedback_confirmation_boosts_low_confidence_prediction(self):
        memory = FeedbackMemory(
            [
                FeedbackRecord(
                    ticket_id="F2",
                    cleaned_text="I want the relationship with this account to end.",
                    correct_category="account_closure",
                    correct_urgency="medium",
                )
            ]
        )
        classification = Classification("account_closure", "medium", 0.52, "Weak closure evidence.", True)
        adjusted, info = memory.apply("F2", "I want the relationship with this account to end.", classification)

        self.assertTrue(info["feedback_applied"])
        self.assertEqual(adjusted.category, "account_closure")
        self.assertGreaterEqual(adjusted.confidence, 0.9)
        self.assertFalse(adjusted.needs_human_review)


if __name__ == "__main__":
    unittest.main()
