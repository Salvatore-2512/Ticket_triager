from __future__ import annotations

from pathlib import Path

from triage.classification import build_classification_prompt, parse_classification, prediction_record
from triage.evaluation import compute_comparisons, compute_confusion_summary, compute_evaluation
from triage.feedback import build_feedback_summary, load_feedback
from triage.io import load_schema, load_tickets, write_json
from triage.llm import LLMProvider, MockLLMProvider, log_llm_call, save_raw_output
from triage.models import ROUTE_AUTO
from triage.preprocessing import preprocess_ticket
from triage.replies import build_reply_prompt, internal_review_note, normalize_reply
from triage.routing import route_ticket


STAGES = [
    "INIT",
    "INPUTS_LOADED",
    "TEXT_PREPROCESSED",
    "MODEL_PROMPTED",
    "STRUCTURED_OUTPUT_PARSED",
    "CONFIDENCE_CHECKED",
    "ROUTED",
    "RESPONSE_GENERATED",
    "RESULTS_SAVED",
    "EVALUATION_COMPUTED",
    "VALIDATION_COMPLETED",
]


def provider_from_name(name: str) -> LLMProvider:
    if name != "mock":
        raise ValueError("only the deterministic mock provider is available in this checkout")
    return MockLLMProvider()


def clear_raw_model_outputs(raw_dir: Path) -> None:
    for stage in ["classification", "reply_generation"]:
        stage_dir = raw_dir / stage
        if not stage_dir.exists():
            continue
        for path in stage_dir.glob("*.json"):
            path.unlink()


def run_pipeline(
    tickets_path: Path,
    schema_path: Path,
    out_dir: Path,
    provider: LLMProvider | None = None,
    confidence_threshold: float = 0.65,
    feedback_path: Path | None = None,
) -> dict[str, object]:
    provider = provider or MockLLMProvider()
    stages_completed = ["INIT"]
    out_dir.mkdir(parents=True, exist_ok=True)
    calls_path = out_dir / "llm_calls.jsonl"
    calls_path.write_text("", encoding="utf-8")

    schema = load_schema(schema_path)
    tickets = load_tickets(tickets_path, schema)
    feedback_memory = load_feedback(feedback_path, schema)
    stages_completed.append("INPUTS_LOADED")

    preprocessed = [preprocess_ticket(ticket) for ticket in tickets]
    write_json(out_dir / "preprocessed_tickets.json", preprocessed)
    stages_completed.append("TEXT_PREPROCESSED")

    raw_dir = out_dir / "artifacts" / "raw_model_outputs"
    clear_raw_model_outputs(raw_dir)
    prediction_records = []
    applied_feedback_records = []
    classifications_by_ticket = {}
    for item in preprocessed:
        ticket_id = str(item["ticket_id"])
        cleaned_text = str(item["cleaned_text"])
        feedback_examples = feedback_memory.relevant_examples(cleaned_text)
        prompt = build_classification_prompt(cleaned_text, schema, feedback_examples)
        raw_output = provider.classify(prompt, ticket_id, cleaned_text, schema)
        artifact = raw_dir / "classification" / f"{ticket_id}.json"
        save_raw_output(artifact, prompt, raw_output)
        log_llm_call(calls_path, "classification", ticket_id, provider, prompt, artifact)
        classification, parse_error, parse_method = parse_classification(raw_output, schema)
        feedback_info = None
        if classification is not None:
            classification, feedback_info = feedback_memory.apply(ticket_id, cleaned_text, classification)
            applied_feedback_records.append({"ticket_id": ticket_id, **feedback_info})
        else:
            feedback_info = {
                "feedback_applied": False,
                "feedback_reason": "feedback skipped because classification was invalid",
                "feedback_source_ticket_id": None,
                "feedback_similarity": 0.0,
            }
            applied_feedback_records.append({"ticket_id": ticket_id, **feedback_info})
        prediction_records.append(
            prediction_record(ticket_id, raw_output, classification, parse_error, parse_method, feedback_info)
        )
        classifications_by_ticket[ticket_id] = (classification, parse_error)
    stages_completed.extend(["MODEL_PROMPTED", "STRUCTURED_OUTPUT_PARSED"])
    write_json(out_dir / "parsed_predictions.json", prediction_records)

    routing_decisions = []
    for record in prediction_records:
        ticket_id = str(record["ticket_id"])
        classification, parse_error = classifications_by_ticket[ticket_id]
        decision = route_ticket(classification, confidence_threshold, parse_error)
        decision["ticket_id"] = ticket_id
        routing_decisions.append(decision)
    stages_completed.extend(["CONFIDENCE_CHECKED", "ROUTED"])
    write_json(out_dir / "routing_decisions.json", routing_decisions)

    preprocessed_by_ticket = {str(item["ticket_id"]): item for item in preprocessed}
    prediction_by_ticket = {str(item["ticket_id"]): item for item in prediction_records}
    routing_by_ticket = {str(item["ticket_id"]): item for item in routing_decisions}
    results = []
    for ticket in tickets:
        prediction = prediction_by_ticket[ticket.ticket_id]
        decision = routing_by_ticket[ticket.ticket_id]
        category = prediction.get("category")
        urgency = prediction.get("urgency")
        customer_reply = None
        note = None
        if decision["route"] == ROUTE_AUTO and isinstance(category, str) and isinstance(urgency, str):
            cleaned_text = str(preprocessed_by_ticket[ticket.ticket_id]["cleaned_text"])
            prompt = build_reply_prompt(cleaned_text, category, urgency)
            raw_reply = provider.generate_reply(prompt, ticket.ticket_id, cleaned_text, category, urgency)
            customer_reply = normalize_reply(raw_reply)
            artifact = raw_dir / "reply_generation" / f"{ticket.ticket_id}.json"
            save_raw_output(artifact, prompt, customer_reply)
            log_llm_call(calls_path, "reply_generation", ticket.ticket_id, provider, prompt, artifact)
        else:
            note = internal_review_note(str(decision["routing_reason"]), prediction)

        results.append(
            {
                "ticket_id": ticket.ticket_id,
                "predicted_category": category,
                "predicted_urgency": urgency,
                "confidence": decision["confidence"],
                "route": decision["route"],
                "customer_reply": customer_reply,
                "internal_note": note,
            }
        )
    stages_completed.append("RESPONSE_GENERATED")
    write_json(out_dir / "triage_results.json", results)
    stages_completed.append("RESULTS_SAVED")

    comparisons = compute_comparisons(tickets, results)
    report = compute_evaluation(comparisons, routing_decisions, prediction_records)
    confusion = compute_confusion_summary(comparisons)
    write_json(out_dir / "prediction_comparison.json", comparisons)
    write_json(out_dir / "evaluation_report.json", report)
    write_json(out_dir / "confusion_summary.json", confusion)
    write_json(out_dir / "feedback_summary.json", build_feedback_summary(feedback_memory, applied_feedback_records))
    stages_completed.append("EVALUATION_COMPUTED")

    write_json(out_dir / "pipeline_state.json", {"stages_completed": stages_completed + ["VALIDATION_COMPLETED"]})
    return {
        "stages_completed": stages_completed,
        "evaluation_report": report,
        "output_dir": str(out_dir),
    }
