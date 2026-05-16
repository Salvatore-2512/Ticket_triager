from __future__ import annotations

import json


def build_reply_prompt(cleaned_text: str, category: str, urgency: str) -> str:
    return (
        "Write a short customer support draft reply.\n"
        "Requirements: 2-4 sentences, acknowledge the issue, avoid account-specific facts, "
        "stay consistent with the category and urgency, and do not promise actions not stated in the ticket.\n"
        f"Predicted category: {category}\n"
        f"Predicted urgency: {urgency}\n"
        f"Ticket: {cleaned_text}"
    )


def normalize_reply(raw_reply: str) -> str:
    return " ".join(raw_reply.strip().split())


def internal_review_note(routing_reason: str, prediction: dict[str, object]) -> str:
    reason = prediction.get("parse_error") or routing_reason
    return f"Escalated to human review because {reason}."


def save_reply_artifact_body(reply: str) -> dict[str, str]:
    return {"reply": reply}


def save_note_artifact_body(note: str) -> dict[str, str]:
    return {"internal_note": note}
