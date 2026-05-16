import unittest

from triage.evaluation import compute_comparisons, compute_confusion_summary, compute_evaluation
from triage.models import Ticket


class EvaluationTests(unittest.TestCase):
    def test_computes_metrics_and_confusion(self):
        tickets = [
            Ticket("T1", "message", "billing", "high"),
            Ticket("T2", "message", "verification", "medium"),
        ]
        results = [
            {
                "ticket_id": "T1",
                "predicted_category": "billing",
                "predicted_urgency": "high",
                "route": "auto_triage",
            },
            {
                "ticket_id": "T2",
                "predicted_category": "billing",
                "predicted_urgency": "low",
                "route": "human_review",
            },
        ]
        comparisons = compute_comparisons(tickets, results)
        report = compute_evaluation(
            comparisons,
            [{"route": "auto_triage"}, {"route": "human_review"}],
            [{"valid": True}, {"valid": False}],
        )
        self.assertEqual(report["category_accuracy"], 0.5)
        self.assertEqual(report["urgency_accuracy"], 0.5)
        self.assertEqual(report["human_review_count"], 1)
        self.assertEqual(report["parse_validation_failure_count"], 1)
        self.assertEqual(compute_confusion_summary(comparisons), {"verification -> billing": 1})


if __name__ == "__main__":
    unittest.main()
