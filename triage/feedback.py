from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from triage.io import read_json
from triage.models import Classification, LabelSchema, ValidationError
from triage.preprocessing import clean_text


TOKEN_RE = re.compile(r"[a-z0-9']+")
STOP_WORDS = {
    "a",
    "about",
    "after",
    "and",
    "are",
    "as",
    "at",
    "be",
    "but",
    "by",
    "can",
    "do",
    "for",
    "from",
    "had",
    "has",
    "have",
    "how",
    "i",
    "if",
    "in",
    "is",
    "it",
    "me",
    "my",
    "of",
    "on",
    "or",
    "please",
    "so",
    "that",
    "the",
    "this",
    "to",
    "was",
    "what",
    "when",
    "why",
    "with",
    "you",
    "your",
}


@dataclass(frozen=True)
class FeedbackRecord:
    ticket_id: str
    cleaned_text: str
    correct_category: str | None = None
    correct_urgency: str | None = None
    user_response: str | None = None
    note: str | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any], schema: LabelSchema) -> "FeedbackRecord":
        ticket_id = data.get("ticket_id")
        if not isinstance(ticket_id, str) or not ticket_id.strip():
            raise ValidationError("feedback ticket_id must be a non-empty string")

        text = data.get("customer_message") or data.get("cleaned_text") or data.get("message")
        if not isinstance(text, str) or not text.strip():
            raise ValidationError(f"feedback for {ticket_id!r} must include customer_message")

        category = data.get("correct_category")
        urgency = data.get("correct_urgency")
        if category is not None:
            if not isinstance(category, str):
                raise ValidationError(f"feedback correct_category for {ticket_id!r} must be a string")
            schema.validate_category(category)
        if urgency is not None:
            if not isinstance(urgency, str):
                raise ValidationError(f"feedback correct_urgency for {ticket_id!r} must be a string")
            schema.validate_urgency(urgency)
        if category is None and urgency is None:
            raise ValidationError(f"feedback for {ticket_id!r} must include a corrected label")

        user_response = data.get("user_response")
        note = data.get("note")
        return cls(
            ticket_id=ticket_id,
            cleaned_text=clean_text(text),
            correct_category=category,
            correct_urgency=urgency,
            user_response=user_response if isinstance(user_response, str) else None,
            note=note if isinstance(note, str) else None,
        )


def tokenize(text: str) -> set[str]:
    return {token for token in TOKEN_RE.findall(text.lower()) if token not in STOP_WORDS and len(token) > 2}


def similarity(left: str, right: str) -> float:
    left_tokens = tokenize(left)
    right_tokens = tokenize(right)
    if not left_tokens or not right_tokens:
        return 0.0
    return len(left_tokens & right_tokens) / len(left_tokens | right_tokens)


class FeedbackMemory:
    def __init__(self, records: list[FeedbackRecord] | None = None, source_path: Path | None = None):
        self.records = records or []
        self.source_path = source_path

    def relevant_examples(self, cleaned_text: str, limit: int = 3) -> list[dict[str, object]]:
        scored = [
            (similarity(cleaned_text, record.cleaned_text), record)
            for record in self.records
        ]
        examples = []
        for score, record in sorted(scored, key=lambda item: item[0], reverse=True)[:limit]:
            if score <= 0.0:
                continue
            examples.append(
                {
                    "ticket_id": record.ticket_id,
                    "similarity": round(score, 3),
                    "correct_category": record.correct_category,
                    "correct_urgency": record.correct_urgency,
                    "note": record.note,
                }
            )
        return examples

    def apply(
        self,
        ticket_id: str,
        cleaned_text: str,
        classification: Classification,
        similarity_threshold: float = 0.5,
    ) -> tuple[Classification, dict[str, object]]:
        exact_matches = [record for record in self.records if record.ticket_id == ticket_id]
        if exact_matches:
            record = exact_matches[-1]
            score = 1.0
            reason = f"applied feedback from exact ticket_id match {record.ticket_id}"
        else:
            scored = [(similarity(cleaned_text, record.cleaned_text), record) for record in self.records]
            score, record = max(scored, key=lambda item: item[0], default=(0.0, None))
            if record is None or score < similarity_threshold:
                return classification, {
                    "feedback_applied": False,
                    "feedback_reason": None,
                    "feedback_source_ticket_id": None,
                    "feedback_similarity": round(score, 3),
                }
            reason = f"applied feedback from similar ticket {record.ticket_id}"

        category = record.correct_category or classification.category
        urgency = record.correct_urgency or classification.urgency
        if category == classification.category and urgency == classification.urgency:
            boosted_confidence = max(classification.confidence, 0.9 if score == 1.0 else 0.72 + (score * 0.16))
            if boosted_confidence > classification.confidence:
                adjusted = Classification(
                    category=classification.category,
                    urgency=classification.urgency,
                    confidence=round(boosted_confidence, 3),
                    reasoning_summary=f"{classification.reasoning_summary} Feedback memory confirmed the label.",
                    needs_human_review=False,
                )
                return adjusted, {
                    "feedback_applied": True,
                    "feedback_reason": f"confirmed prediction with feedback from {record.ticket_id}",
                    "feedback_source_ticket_id": record.ticket_id,
                    "feedback_similarity": round(score, 3),
                    "model_category_before_feedback": classification.category,
                    "model_urgency_before_feedback": classification.urgency,
                    "model_confidence_before_feedback": classification.confidence,
                }
            return classification, {
                "feedback_applied": False,
                "feedback_reason": "feedback matched current prediction",
                "feedback_source_ticket_id": record.ticket_id,
                "feedback_similarity": round(score, 3),
            }

        adjusted = Classification(
            category=category,
            urgency=urgency,
            confidence=max(classification.confidence, 0.9 if score == 1.0 else 0.76),
            reasoning_summary=f"{classification.reasoning_summary} Feedback memory adjusted the label.",
            needs_human_review=False,
        )
        return adjusted, {
            "feedback_applied": True,
            "feedback_reason": reason,
            "feedback_source_ticket_id": record.ticket_id,
            "feedback_similarity": round(score, 3),
            "model_category_before_feedback": classification.category,
            "model_urgency_before_feedback": classification.urgency,
            "model_confidence_before_feedback": classification.confidence,
        }


def load_feedback(path: Path | None, schema: LabelSchema) -> FeedbackMemory:
    if path is None:
        return FeedbackMemory()
    if not path.exists():
        raise ValidationError(f"feedback file does not exist: {path}")

    records: list[FeedbackRecord] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                data = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValidationError(f"invalid feedback JSONL at {path}:{line_number}: {exc}") from exc
            if not isinstance(data, dict):
                raise ValidationError(f"feedback line {line_number} must be a JSON object")
            records.append(FeedbackRecord.from_dict(data, schema))
    return FeedbackMemory(records, path)


def build_feedback_summary(
    memory: FeedbackMemory,
    applied_records: list[dict[str, object]],
) -> dict[str, object]:
    return {
        "feedback_file": str(memory.source_path) if memory.source_path else None,
        "feedback_records_loaded": len(memory.records),
        "classification_adjustments": sum(1 for item in applied_records if item.get("feedback_applied")),
        "applied_feedback": applied_records,
    }


def load_ticket_message(tickets_path: Path, ticket_id: str) -> str:
    data = read_json(tickets_path)
    if not isinstance(data, list):
        raise ValidationError("tickets file must be a JSON array")
    for item in data:
        if isinstance(item, dict) and item.get("ticket_id") == ticket_id:
            message = item.get("customer_message")
            if isinstance(message, str) and message.strip():
                return message
            break
    raise ValidationError(f"could not find customer_message for ticket_id {ticket_id!r}")
