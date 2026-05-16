from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from triage.io import load_schema, load_tickets, read_json
from triage.models import ROUTE_AUTO, ROUTE_HUMAN


REQUIRED_JSON = [
    "preprocessed_tickets.json",
    "routing_decisions.json",
    "triage_results.json",
    "prediction_comparison.json",
    "evaluation_report.json",
    "parsed_predictions.json",
    "confusion_summary.json",
    "feedback_summary.json",
]


def fail(message: str) -> None:
    raise SystemExit(f"validation failed: {message}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate generated triage pipeline artifacts.")
    parser.add_argument("--tickets", default="tickets.json")
    parser.add_argument("--schema", default="label_schema.json")
    parser.add_argument("--out", default=".")
    return parser.parse_args()


def require_file(path: Path) -> None:
    if not path.exists():
        fail(f"missing required artifact {path}")


def read_json_artifact(path: Path) -> Any:
    require_file(path)
    try:
        return read_json(path)
    except Exception as exc:
        fail(str(exc))


def validate_jsonl(path: Path) -> None:
    require_file(path)
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                fail(f"{path}:{line_number} is not valid JSONL: {exc}")
            for key in ["stage", "ticket_id", "timestamp", "provider", "model", "prompt_hash", "output_artifact"]:
                if key not in record:
                    fail(f"{path}:{line_number} missing {key}")
            artifact = record.get("output_artifact")
            if isinstance(artifact, str) and artifact:
                artifact_path = Path(artifact)
                if not artifact_path.is_absolute():
                    artifact_path = artifact_path if artifact_path.exists() else path.parent / artifact_path
                if not artifact_path.exists():
                    fail(f"{path}:{line_number} output_artifact does not exist: {artifact}")


def main() -> int:
    args = parse_args()
    out_dir = Path(args.out)
    schema = load_schema(Path(args.schema))
    tickets = load_tickets(Path(args.tickets), schema)
    ticket_ids = {ticket.ticket_id for ticket in tickets}

    for filename in REQUIRED_JSON:
        read_json_artifact(out_dir / filename)
    validate_jsonl(out_dir / "llm_calls.jsonl")

    preprocessed = read_json(out_dir / "preprocessed_tickets.json")
    routing = read_json(out_dir / "routing_decisions.json")
    results = read_json(out_dir / "triage_results.json")
    comparisons = read_json(out_dir / "prediction_comparison.json")
    report = read_json(out_dir / "evaluation_report.json")
    parsed_predictions = read_json(out_dir / "parsed_predictions.json")

    if {item.get("ticket_id") for item in preprocessed} != ticket_ids:
        fail("not all tickets received preprocessing records")
    if {item.get("ticket_id") for item in routing} != ticket_ids:
        fail("not all tickets received routing decisions")
    if {item.get("ticket_id") for item in results} != ticket_ids:
        fail("not all tickets received triage results")
    if {item.get("ticket_id") for item in comparisons} != ticket_ids:
        fail("not all tickets received comparison records")
    if {item.get("ticket_id") for item in parsed_predictions} != ticket_ids:
        fail("not all tickets received parsed prediction records")

    for item in routing:
        if item.get("route") not in {ROUTE_AUTO, ROUTE_HUMAN}:
            fail(f"invalid route for {item.get('ticket_id')}")
        if not isinstance(item.get("confidence"), (int, float)):
            fail(f"routing confidence must be numeric for {item.get('ticket_id')}")

    for item in results:
        route = item.get("route")
        category = item.get("predicted_category")
        urgency = item.get("predicted_urgency")
        if route == ROUTE_AUTO:
            if not item.get("customer_reply"):
                fail(f"auto_triage ticket {item.get('ticket_id')} is missing customer_reply")
            if category not in schema.categories:
                fail(f"auto_triage ticket {item.get('ticket_id')} has invalid category")
            if urgency not in schema.urgency_levels:
                fail(f"auto_triage ticket {item.get('ticket_id')} has invalid urgency")
        elif route == ROUTE_HUMAN:
            if not item.get("internal_note"):
                fail(f"human_review ticket {item.get('ticket_id')} is missing internal_note")
            if category is not None and category not in schema.categories:
                fail(f"human_review ticket {item.get('ticket_id')} has invalid category")
            if urgency is not None and urgency not in schema.urgency_levels:
                fail(f"human_review ticket {item.get('ticket_id')} has invalid urgency")
        else:
            fail(f"invalid result route for {item.get('ticket_id')}")

    for key in ["total_tickets", "category_accuracy", "urgency_accuracy", "human_review_count", "parse_validation_failure_count"]:
        if key not in report:
            fail(f"evaluation_report.json missing {key}")
    if report["total_tickets"] != len(tickets):
        fail("evaluation total_tickets does not match input tickets")

    print("validation passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
