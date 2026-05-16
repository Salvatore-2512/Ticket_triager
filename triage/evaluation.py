from __future__ import annotations

from collections import Counter

from triage.models import Ticket


def compute_comparisons(tickets: list[Ticket], results: list[dict[str, object]]) -> list[dict[str, object]]:
    by_ticket = {str(result["ticket_id"]): result for result in results}
    comparisons: list[dict[str, object]] = []
    for ticket in tickets:
        result = by_ticket[ticket.ticket_id]
        predicted_category = result.get("predicted_category")
        predicted_urgency = result.get("predicted_urgency")
        category_match = (
            predicted_category == ticket.expected_category if ticket.expected_category is not None else None
        )
        urgency_match = predicted_urgency == ticket.expected_urgency if ticket.expected_urgency is not None else None
        comparisons.append(
            {
                "ticket_id": ticket.ticket_id,
                "expected_category": ticket.expected_category,
                "predicted_category": predicted_category,
                "category_match": category_match,
                "expected_urgency": ticket.expected_urgency,
                "predicted_urgency": predicted_urgency,
                "urgency_match": urgency_match,
                "route": result.get("route"),
            }
        )
    return comparisons


def accuracy(values: list[bool | None]) -> float | None:
    scored = [value for value in values if value is not None]
    if not scored:
        return None
    return sum(1 for value in scored if value) / len(scored)


def compute_evaluation(
    comparisons: list[dict[str, object]],
    routing_decisions: list[dict[str, object]],
    prediction_records: list[dict[str, object]],
) -> dict[str, object]:
    return {
        "total_tickets": len(comparisons),
        "category_accuracy": accuracy([item["category_match"] for item in comparisons]),
        "urgency_accuracy": accuracy([item["urgency_match"] for item in comparisons]),
        "human_review_count": sum(1 for item in routing_decisions if item.get("route") == "human_review"),
        "parse_validation_failure_count": sum(1 for item in prediction_records if not item.get("valid")),
    }


def compute_confusion_summary(comparisons: list[dict[str, object]]) -> dict[str, int]:
    counter: Counter[str] = Counter()
    for item in comparisons:
        expected = item.get("expected_category")
        predicted = item.get("predicted_category")
        if expected is None or predicted is None or expected == predicted:
            continue
        counter[f"{expected} -> {predicted}"] += 1
    return dict(sorted(counter.items()))
