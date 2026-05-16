from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from triage.feedback import load_ticket_message
from triage.io import append_jsonl, load_schema


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Record human feedback for future triage runs.")
    parser.add_argument("--feedback", default="feedback_data/feedback.jsonl", help="JSONL feedback file to append to.")
    parser.add_argument("--schema", default="label_schema.json", help="Schema used to validate corrected labels.")
    parser.add_argument("--tickets", default=None, help="Optional tickets JSON file to look up the ticket message.")
    parser.add_argument("--ticket-id", required=True)
    parser.add_argument("--customer-message", default=None)
    parser.add_argument("--correct-category", default=None)
    parser.add_argument("--correct-urgency", default=None)
    parser.add_argument("--user-response", default=None, help="Free-form user or reviewer feedback.")
    parser.add_argument("--note", default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    schema = load_schema(Path(args.schema))
    if args.correct_category is not None:
        schema.validate_category(args.correct_category)
    if args.correct_urgency is not None:
        schema.validate_urgency(args.correct_urgency)
    if args.correct_category is None and args.correct_urgency is None:
        raise SystemExit("at least one corrected label is required")

    message = args.customer_message
    if message is None:
        if args.tickets is None:
            raise SystemExit("provide --customer-message or --tickets for message lookup")
        message = load_ticket_message(Path(args.tickets), args.ticket_id)

    record = {
        "ticket_id": args.ticket_id,
        "customer_message": message,
        "correct_category": args.correct_category,
        "correct_urgency": args.correct_urgency,
        "user_response": args.user_response,
        "note": args.note,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    append_jsonl(Path(args.feedback), record)
    print(json.dumps(record, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
