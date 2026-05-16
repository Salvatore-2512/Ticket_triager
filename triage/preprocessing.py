from __future__ import annotations

import re

from triage.models import Ticket


WHITESPACE_RE = re.compile(r"\s+")
PUNCT_RE = re.compile(r"([!?.,])\1{2,}")
WORD_RE = re.compile(r"\b\S+\b")


def clean_text(text: str) -> str:
    normalized = WHITESPACE_RE.sub(" ", text).strip()
    return PUNCT_RE.sub(r"\1\1", normalized)


def preprocess_ticket(ticket: Ticket) -> dict[str, object]:
    cleaned = clean_text(ticket.customer_message)
    return {
        "ticket_id": ticket.ticket_id,
        "original_text": ticket.customer_message,
        "cleaned_text": cleaned,
        "char_count": len(cleaned),
        "word_count": len(WORD_RE.findall(cleaned)),
    }
