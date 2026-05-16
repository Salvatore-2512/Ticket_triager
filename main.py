from __future__ import annotations

import argparse
from pathlib import Path

from triage.pipeline import provider_from_name, run_pipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the AI-powered support ticket triage pipeline.")
    parser.add_argument("--tickets", default="tickets.json", help="Path to tickets JSON file.")
    parser.add_argument("--schema", default="label_schema.json", help="Path to label schema JSON file.")
    parser.add_argument("--out", default=".", help="Directory where artifacts should be written.")
    parser.add_argument("--provider", default="mock", help="LLM provider to use. Default: mock.")
    parser.add_argument("--confidence-threshold", type=float, default=0.65)
    parser.add_argument("--feedback", default=None, help="Optional JSONL file with human feedback corrections.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    provider = provider_from_name(args.provider)
    result = run_pipeline(
        tickets_path=Path(args.tickets),
        schema_path=Path(args.schema),
        out_dir=Path(args.out),
        provider=provider,
        confidence_threshold=args.confidence_threshold,
        feedback_path=Path(args.feedback) if args.feedback else None,
    )
    report = result["evaluation_report"]
    print(f"Wrote artifacts to {result['output_dir']}")
    print(f"Category accuracy: {report['category_accuracy']}")
    print(f"Urgency accuracy: {report['urgency_accuracy']}")
    print(f"Human review count: {report['human_review_count']}")
    print(f"Parse/validation failures: {report['parse_validation_failure_count']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
