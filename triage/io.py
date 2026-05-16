from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from triage.models import LabelSchema, Ticket, ValidationError


def read_json(path: Path) -> Any:
    try:
        with path.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    except FileNotFoundError as exc:
        raise ValidationError(f"missing file: {path}") from exc
    except json.JSONDecodeError as exc:
        raise ValidationError(f"invalid JSON in {path}: {exc}") from exc


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, sort_keys=True)
        handle.write("\n")


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, sort_keys=True) + "\n")


def load_schema(path: Path) -> LabelSchema:
    data = read_json(path)
    if not isinstance(data, dict):
        raise ValidationError("label schema must be a JSON object")
    return LabelSchema.from_dict(data)


def load_tickets(path: Path, schema: LabelSchema) -> list[Ticket]:
    data = read_json(path)
    if not isinstance(data, list):
        raise ValidationError("tickets.json must be a JSON array")
    tickets = [Ticket.from_dict(item, schema) for item in data if isinstance(item, dict)]
    if len(tickets) != len(data):
        raise ValidationError("each ticket must be a JSON object")
    ticket_ids = [ticket.ticket_id for ticket in tickets]
    if len(ticket_ids) != len(set(ticket_ids)):
        raise ValidationError("ticket_id values must be unique")
    return tickets
