from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Protocol

from triage.confidence import estimate_classification
from triage.io import append_jsonl, write_json
from triage.models import LabelSchema


class LLMProvider(Protocol):
    name: str
    model: str

    def classify(self, prompt: str, ticket_id: str, text: str, schema: LabelSchema) -> str:
        ...

    def generate_reply(self, prompt: str, ticket_id: str, text: str, category: str, urgency: str) -> str:
        ...


class MockLLMProvider:
    name = "mock"
    model = "mock-triage-v2"

    def classify(self, prompt: str, ticket_id: str, text: str, schema: LabelSchema) -> str:
        estimate = estimate_classification(text, schema)

        return json.dumps(
            {
                "category": estimate.category,
                "urgency": estimate.urgency,
                "confidence": estimate.confidence,
                "reasoning_summary": estimate.reasoning_summary,
                "needs_human_review": estimate.confidence < 0.65,
            }
        )

    def generate_reply(self, prompt: str, ticket_id: str, text: str, category: str, urgency: str) -> str:
        replies = {
            "billing": "Thanks for contacting us about the funds not appearing in your bank account. Please share any withdrawal reference shown in your account so the support team can review the status without assuming details. We will use the information in your ticket to guide the next check.",
            "verification": "Thanks for your question about account verification after an address change. Please follow the document guidance shown in your account and provide current address documentation if requested. A support specialist can review the submitted documents against the verification requirements.",
            "login_access": "Thanks for letting us know you are still unable to log in after resetting your password. Please avoid repeated reset attempts for now and confirm the email address and error message in your reply. The support team can use those details to investigate the access issue.",
            "technical_issue": "Thanks for reporting the mobile site slowdown and chart freezing. Please share your device, browser, and approximate time the issue happened if available. These details will help support review the technical problem more accurately.",
            "account_closure": "Thanks for telling us you want to close your account permanently. Please confirm that request through the account closure flow or reply with any required confirmation details requested by support. The team will handle the request according to the account closure process.",
            "feature_request": "Thanks for sharing your suggestion. Dark mode for the dashboard is useful feedback, and we can pass it to the product team for consideration. We cannot promise a release timeline, but your request has been noted.",
            "other": "Thanks for contacting support. We have received your message and will review the details you provided. If you have any screenshots or reference numbers, please include them in your reply.",
        }
        return replies.get(category, replies["other"])


def prompt_hash(prompt: str) -> str:
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()


def log_llm_call(
    log_path: Path,
    stage: str,
    ticket_id: str,
    provider: LLMProvider,
    prompt: str,
    output_artifact: Path,
) -> None:
    append_jsonl(
        log_path,
        {
            "stage": stage,
            "ticket_id": ticket_id,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "provider": provider.name,
            "model": provider.model,
            "prompt_hash": prompt_hash(prompt),
            "output_artifact": str(output_artifact),
        },
    )


def save_raw_output(path: Path, prompt: str, raw_output: str) -> None:
    write_json(path, {"prompt_hash": prompt_hash(prompt), "raw_output": raw_output})
