from __future__ import annotations

import json
import re
from typing import Any

from triage.models import Classification, LabelSchema, ValidationError


JSON_OBJECT_RE = re.compile(r"\{.*\}", re.DOTALL)


def build_classification_prompt(
    cleaned_text: str,
    schema: LabelSchema,
    feedback_examples: list[dict[str, object]] | None = None,
) -> str:
    feedback_section = ""
    if feedback_examples:
        feedback_section = (
            "Relevant historical human feedback examples:\n"
            f"{json.dumps(feedback_examples, sort_keys=True)}\n"
        )
    return (
        "Classify this customer support ticket.\n"
        f"Allowed categories: {json.dumps(schema.categories)}\n"
        f"Allowed urgency levels: {json.dumps(schema.urgency_levels)}\n"
        f"{feedback_section}"
        "Return valid JSON only with keys: category, urgency, confidence, "
        "reasoning_summary, needs_human_review.\n"
        "Confidence must be a number from 0 to 1.\n"
        f"Ticket: {cleaned_text}"
    )


def parse_classification(raw_output: str, schema: LabelSchema) -> tuple[Classification | None, str | None, str]:
    parse_method = "json.loads"
    try:
        data = json.loads(raw_output)
    except json.JSONDecodeError:
        parse_method = "json_object_extraction"
        match = JSON_OBJECT_RE.search(raw_output)
        if not match:
            return None, "response did not contain a JSON object", parse_method
        try:
            data = json.loads(match.group(0))
        except json.JSONDecodeError as exc:
            return None, f"extracted JSON object was invalid: {exc}", parse_method

    if not isinstance(data, dict):
        return None, "classification response must be a JSON object", parse_method
    try:
        return Classification.from_dict(data, schema), None, parse_method
    except ValidationError as exc:
        return None, str(exc), parse_method


def prediction_record(
    ticket_id: str,
    raw_output: str,
    classification: Classification | None,
    parse_error: str | None,
    parse_method: str,
    feedback_info: dict[str, object] | None = None,
) -> dict[str, Any]:
    feedback_info = feedback_info or {
        "feedback_applied": False,
        "feedback_reason": None,
        "feedback_source_ticket_id": None,
        "feedback_similarity": 0.0,
    }
    record: dict[str, Any] = {
        "ticket_id": ticket_id,
        "raw_output": raw_output,
        "parse_method": parse_method,
        "parse_error": parse_error,
        **feedback_info,
    }
    if classification is None:
        record.update(
            {
                "category": None,
                "urgency": None,
                "confidence": 0.0,
                "reasoning_summary": None,
                "needs_human_review": True,
                "valid": False,
            }
        )
    else:
        record.update(
            {
                "category": classification.category,
                "urgency": classification.urgency,
                "confidence": classification.confidence,
                "reasoning_summary": classification.reasoning_summary,
                "needs_human_review": classification.needs_human_review,
                "valid": True,
            }
        )
    return record
