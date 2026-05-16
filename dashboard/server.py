from __future__ import annotations

import argparse
import json
import mimetypes
import subprocess
import sys
from datetime import datetime, timezone
from http.server import HTTPServer, BaseHTTPRequestHandler
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from triage.feedback import FeedbackRecord
from triage.io import append_jsonl, load_schema, load_tickets, read_json
from triage.pipeline import provider_from_name, run_pipeline


STATIC_DIR = Path(__file__).resolve().parent / "static"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the local triage dashboard.")
    parser.add_argument("--tickets", default="tickets.json")
    parser.add_argument("--schema", default="label_schema.json")
    parser.add_argument("--out", default="outputs/current")
    parser.add_argument("--feedback", default="feedback_data/feedback.jsonl")
    parser.add_argument("--provider", default="mock")
    parser.add_argument("--confidence-threshold", type=float, default=0.65)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    return parser.parse_args()


def path_from_config(value: str) -> Path:
    path = Path(value).expanduser()
    if path.is_absolute():
        return path
    return ROOT / path


def optional_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    return read_json(path)


def optional_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def ticket_to_dict(ticket: Any) -> dict[str, Any]:
    return {
        "ticket_id": ticket.ticket_id,
        "customer_message": ticket.customer_message,
        "expected_category": ticket.expected_category,
        "expected_urgency": ticket.expected_urgency,
    }


def load_state(config: dict[str, Any]) -> dict[str, Any]:
    tickets_path = path_from_config(config["tickets"])
    schema_path = path_from_config(config["schema"])
    out_dir = path_from_config(config["out"])
    schema = load_schema(schema_path)
    tickets = load_tickets(tickets_path, schema)

    artifact_names = [
        "preprocessed_tickets.json",
        "routing_decisions.json",
        "triage_results.json",
        "prediction_comparison.json",
        "evaluation_report.json",
        "confusion_summary.json",
        "feedback_summary.json",
        "parsed_predictions.json",
        "pipeline_state.json",
        "llm_calls.jsonl",
    ]
    missing = [name for name in artifact_names if not (out_dir / name).exists()]

    return {
        "config": config,
        "schema": {
            "categories": schema.categories,
            "urgency_levels": schema.urgency_levels,
        },
        "tickets": [ticket_to_dict(ticket) for ticket in tickets],
        "preprocessed": optional_json(out_dir / "preprocessed_tickets.json", []),
        "routing_decisions": optional_json(out_dir / "routing_decisions.json", []),
        "triage_results": optional_json(out_dir / "triage_results.json", []),
        "prediction_comparison": optional_json(out_dir / "prediction_comparison.json", []),
        "evaluation_report": optional_json(out_dir / "evaluation_report.json", {}),
        "confusion_summary": optional_json(out_dir / "confusion_summary.json", {}),
        "feedback_summary": optional_json(out_dir / "feedback_summary.json", {}),
        "parsed_predictions": optional_json(out_dir / "parsed_predictions.json", []),
        "pipeline_state": optional_json(out_dir / "pipeline_state.json", {}),
        "llm_calls": optional_jsonl(out_dir / "llm_calls.jsonl"),
        "missing_artifacts": missing,
    }


class DashboardServer(HTTPServer):
    def __init__(self, server_address: tuple[str, int], config: dict[str, Any]):
        super().__init__(server_address, DashboardHandler)
        self.config = config


class DashboardHandler(BaseHTTPRequestHandler):
    server: DashboardServer

    def log_message(self, format: str, *args: Any) -> None:
        sys.stderr.write("%s - %s\n" % (self.log_date_time_string(), format % args))

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/api/state":
            self.write_api_response(lambda: load_state(self.server.config))
            return
        if parsed.path == "/api/raw":
            self.write_api_response(lambda: self.raw_artifact(parse_qs(parsed.query)))
            return
        self.serve_static(parsed.path)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/api/run":
            self.write_api_response(lambda: self.run_pipeline_from_request())
            return
        if parsed.path == "/api/feedback":
            self.write_api_response(lambda: self.record_feedback())
            return
        if parsed.path == "/api/validate":
            self.write_api_response(lambda: self.validate_artifacts())
            return
        self.send_error(404)

    def serve_static(self, request_path: str) -> None:
        if request_path in {"", "/"}:
            request_path = "/index.html"
        target = (STATIC_DIR / request_path.lstrip("/")).resolve()
        if not str(target).startswith(str(STATIC_DIR.resolve())) or not target.exists() or target.is_dir():
            self.send_error(404)
            return
        content_type = mimetypes.guess_type(str(target))[0] or "application/octet-stream"
        data = target.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def read_body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        raw = self.rfile.read(length).decode("utf-8")
        data = json.loads(raw)
        if not isinstance(data, dict):
            raise ValueError("request body must be a JSON object")
        return data

    def write_api_response(self, handler: Any) -> None:
        try:
            payload = {"ok": True, "data": handler()}
            status = 200
        except Exception as exc:
            payload = {"ok": False, "error": str(exc)}
            status = 400
        raw = json.dumps(payload, sort_keys=True).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def update_config_from_payload(self, payload: dict[str, Any]) -> None:
        for key in ["tickets", "schema", "out", "feedback", "provider"]:
            value = payload.get(key)
            if isinstance(value, str) and value.strip():
                self.server.config[key] = value.strip()
        threshold = payload.get("confidence_threshold")
        if isinstance(threshold, (int, float)):
            self.server.config["confidence_threshold"] = float(threshold)

    def run_pipeline_from_request(self) -> dict[str, Any]:
        payload = self.read_body()
        self.update_config_from_payload(payload)
        provider = provider_from_name(self.server.config["provider"])
        feedback_value = self.server.config.get("feedback")
        feedback_path = path_from_config(feedback_value) if feedback_value else None
        run_pipeline(
            tickets_path=path_from_config(self.server.config["tickets"]),
            schema_path=path_from_config(self.server.config["schema"]),
            out_dir=path_from_config(self.server.config["out"]),
            provider=provider,
            confidence_threshold=float(self.server.config["confidence_threshold"]),
            feedback_path=feedback_path if feedback_path and feedback_path.exists() else None,
        )
        return load_state(self.server.config)

    def record_feedback(self) -> dict[str, Any]:
        payload = self.read_body()
        self.update_config_from_payload(payload)
        schema = load_schema(path_from_config(self.server.config["schema"]))
        record = {
            "ticket_id": payload.get("ticket_id"),
            "customer_message": payload.get("customer_message"),
            "correct_category": payload.get("correct_category") or None,
            "correct_urgency": payload.get("correct_urgency") or None,
            "user_response": payload.get("user_response") or None,
            "note": payload.get("note") or None,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        FeedbackRecord.from_dict(record, schema)
        feedback_path = path_from_config(self.server.config["feedback"])
        append_jsonl(feedback_path, record)
        return {"feedback_file": str(feedback_path), "record": record}

    def validate_artifacts(self) -> dict[str, Any]:
        payload = self.read_body()
        self.update_config_from_payload(payload)
        command = [
            sys.executable,
            str(ROOT / "validate.py"),
            "--tickets",
            str(path_from_config(self.server.config["tickets"])),
            "--schema",
            str(path_from_config(self.server.config["schema"])),
            "--out",
            str(path_from_config(self.server.config["out"])),
        ]
        result = subprocess.run(command, capture_output=True, text=True, timeout=30)
        return {
            "returncode": result.returncode,
            "stdout": result.stdout.strip(),
            "stderr": result.stderr.strip(),
            "passed": result.returncode == 0,
        }

    def raw_artifact(self, query: dict[str, list[str]]) -> dict[str, Any]:
        stage = query.get("stage", [""])[0]
        ticket_id = query.get("ticket_id", [""])[0]
        if stage not in {"classification", "reply_generation"}:
            raise ValueError("stage must be classification or reply_generation")
        if not ticket_id:
            raise ValueError("ticket_id is required")
        path = path_from_config(self.server.config["out"]) / "artifacts" / "raw_model_outputs" / stage / f"{ticket_id}.json"
        return {"path": str(path), "artifact": optional_json(path, None)}


def main() -> int:
    args = parse_args()
    config = {
        "tickets": args.tickets,
        "schema": args.schema,
        "out": args.out,
        "feedback": args.feedback,
        "provider": args.provider,
        "confidence_threshold": args.confidence_threshold,
    }
    server = DashboardServer((args.host, args.port), config)
    print(f"Dashboard running at http://{args.host}:{args.port}")
    server.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
