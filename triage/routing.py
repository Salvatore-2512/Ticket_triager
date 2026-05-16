from __future__ import annotations

from triage.models import Classification, ROUTE_AUTO, ROUTE_HUMAN


def route_ticket(
    classification: Classification | None,
    threshold: float = 0.65,
    parse_error: str | None = None,
) -> dict[str, object]:
    if classification is None:
        return {
            "route": ROUTE_HUMAN,
            "confidence": 0.0,
            "routing_reason": f"classification invalid or unparsable: {parse_error or 'unknown error'}",
        }

    if classification.confidence < threshold:
        return {
            "route": ROUTE_HUMAN,
            "confidence": classification.confidence,
            "routing_reason": f"confidence {classification.confidence:.2f} < threshold {threshold:.2f}",
        }

    return {
        "route": ROUTE_AUTO,
        "confidence": classification.confidence,
        "routing_reason": f"confidence {classification.confidence:.2f} >= threshold {threshold:.2f}",
    }
