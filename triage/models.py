from __future__ import annotations

from dataclasses import dataclass
from typing import Any


ROUTE_AUTO = "auto_triage"
ROUTE_HUMAN = "human_review"


class ValidationError(ValueError):
    """Raised when input or model output does not match the expected shape."""


@dataclass(frozen=True)
class LabelSchema:
    categories: list[str]
    urgency_levels: list[str]

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "LabelSchema":
        categories = data.get("categories")
        urgency_levels = data.get("urgency_levels")
        if not isinstance(categories, list) or not categories:
            raise ValidationError("label_schema.json must contain a non-empty categories list")
        if not isinstance(urgency_levels, list) or not urgency_levels:
            raise ValidationError("label_schema.json must contain a non-empty urgency_levels list")
        if not all(isinstance(item, str) and item for item in categories):
            raise ValidationError("categories must be non-empty strings")
        if not all(isinstance(item, str) and item for item in urgency_levels):
            raise ValidationError("urgency_levels must be non-empty strings")
        return cls(categories=categories, urgency_levels=urgency_levels)

    def validate_category(self, value: str) -> None:
        if value not in self.categories:
            raise ValidationError(f"invalid category: {value!r}")

    def validate_urgency(self, value: str) -> None:
        if value not in self.urgency_levels:
            raise ValidationError(f"invalid urgency: {value!r}")


@dataclass(frozen=True)
class Ticket:
    ticket_id: str
    customer_message: str
    expected_category: str | None = None
    expected_urgency: str | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any], schema: LabelSchema | None = None) -> "Ticket":
        ticket_id = data.get("ticket_id")
        message = data.get("customer_message")
        if not isinstance(ticket_id, str) or not ticket_id.strip():
            raise ValidationError("ticket_id must be a non-empty string")
        if not isinstance(message, str) or not message.strip():
            raise ValidationError(f"ticket {ticket_id!r} customer_message must be a non-empty string")

        expected_category = data.get("expected_category")
        expected_urgency = data.get("expected_urgency")
        if expected_category is not None and not isinstance(expected_category, str):
            raise ValidationError(f"ticket {ticket_id!r} expected_category must be a string when present")
        if expected_urgency is not None and not isinstance(expected_urgency, str):
            raise ValidationError(f"ticket {ticket_id!r} expected_urgency must be a string when present")
        if schema and expected_category is not None:
            schema.validate_category(expected_category)
        if schema and expected_urgency is not None:
            schema.validate_urgency(expected_urgency)

        return cls(
            ticket_id=ticket_id,
            customer_message=message,
            expected_category=expected_category,
            expected_urgency=expected_urgency,
        )


@dataclass(frozen=True)
class Classification:
    category: str
    urgency: str
    confidence: float
    reasoning_summary: str
    needs_human_review: bool

    @classmethod
    def from_dict(cls, data: dict[str, Any], schema: LabelSchema) -> "Classification":
        category = data.get("category")
        urgency = data.get("urgency")
        confidence = data.get("confidence")
        reasoning = data.get("reasoning_summary")
        needs_review = data.get("needs_human_review")

        if not isinstance(category, str):
            raise ValidationError("category must be a string")
        schema.validate_category(category)
        if not isinstance(urgency, str):
            raise ValidationError("urgency must be a string")
        schema.validate_urgency(urgency)
        if not isinstance(confidence, (int, float)) or isinstance(confidence, bool):
            raise ValidationError("confidence must be a number")
        confidence = float(confidence)
        if confidence < 0.0 or confidence > 1.0:
            raise ValidationError("confidence must be between 0 and 1")
        if not isinstance(reasoning, str) or not reasoning.strip():
            raise ValidationError("reasoning_summary must be a non-empty string")
        if not isinstance(needs_review, bool):
            raise ValidationError("needs_human_review must be a boolean")

        return cls(
            category=category,
            urgency=urgency,
            confidence=confidence,
            reasoning_summary=reasoning.strip(),
            needs_human_review=needs_review,
        )
