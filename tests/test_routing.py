import unittest

from triage.models import Classification, ROUTE_AUTO, ROUTE_HUMAN
from triage.routing import route_ticket


class RoutingTests(unittest.TestCase):
    def test_routes_below_threshold_to_human_review(self):
        classification = Classification("billing", "medium", 0.64, "reason", False)
        self.assertEqual(route_ticket(classification)["route"], ROUTE_HUMAN)

    def test_routes_at_threshold_to_auto_triage(self):
        classification = Classification("billing", "medium", 0.65, "reason", False)
        self.assertEqual(route_ticket(classification)["route"], ROUTE_AUTO)

    def test_routes_parse_failure_to_human_review(self):
        self.assertEqual(route_ticket(None, parse_error="bad json")["route"], ROUTE_HUMAN)


if __name__ == "__main__":
    unittest.main()
