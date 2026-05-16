from __future__ import annotations

import re
from dataclasses import dataclass

from triage.models import LabelSchema


WORD_RE = re.compile(r"[a-z0-9']+")


@dataclass(frozen=True)
class RuleMatch:
    phrase: str
    weight: float


@dataclass(frozen=True)
class ClassificationEstimate:
    category: str
    urgency: str
    confidence: float
    reasoning_summary: str


CATEGORY_EVIDENCE: dict[str, list[tuple[str, float]]] = {
    "billing": [
        ("withdrawal", 3.2),
        ("withdrew", 3.0),
        ("withdraw", 3.0),
        ("payout", 3.0),
        ("deposit", 2.8),
        ("funds", 2.6),
        ("payment", 2.5),
        ("charged", 2.5),
        ("refund", 2.4),
        ("balance", 2.1),
        ("transfer", 2.0),
        ("card", 1.4),
        ("bank account", 1.4),
        ("money", 1.3),
        ("pending", 1.1),
    ],
    "verification": [
        ("proof of address", 3.6),
        ("identity document", 3.4),
        ("document", 2.8),
        ("documents", 2.8),
        ("verify", 2.8),
        ("verification", 2.8),
        ("passport", 2.6),
        ("identity", 2.6),
        ("national id", 2.6),
        ("residency card", 2.5),
        ("address", 2.3),
        ("utility bill", 2.2),
        ("bank statement", 1.8),
        ("kyc", 1.8),
    ],
    "login_access": [
        ("can't log in", 3.8),
        ("cannot log in", 3.8),
        ("log in", 3.2),
        ("login", 3.2),
        ("sign-in", 3.0),
        ("sign in", 3.0),
        ("password", 2.9),
        ("invalid credentials", 2.9),
        ("credentials", 2.7),
        ("reset link", 2.5),
        ("reset", 2.2),
        ("locked", 2.1),
        ("code", 1.5),
        ("expired", 1.2),
        ("access", 1.1),
    ],
    "technical_issue": [
        ("stops responding", 3.1),
        ("freezes", 3.0),
        ("freeze", 3.0),
        ("crashes", 3.0),
        ("crash", 3.0),
        ("error", 2.8),
        ("bug", 2.6),
        ("blank", 2.0),
        ("slow", 2.0),
        ("chart", 1.9),
        ("browser", 1.7),
        ("safari", 1.6),
        ("android", 1.6),
        ("mobile site", 1.6),
        ("mobile", 1.2),
        ("buttons", 1.2),
        ("spinning", 1.2),
        ("overlap", 1.1),
    ],
    "account_closure": [
        ("close my account", 4.0),
        ("close account", 3.8),
        ("delete my account", 3.8),
        ("shut down", 3.0),
        ("close this chapter", 2.8),
        ("final exit", 2.8),
        ("former account", 2.7),
        ("account retired", 2.7),
        ("remove the account", 2.6),
        ("account anymore", 2.5),
        ("permanently", 2.2),
        ("done here", 1.9),
        ("finished", 1.4),
    ],
    "feature_request": [
        ("would be great", 3.2),
        ("tiny wish", 3.0),
        ("i wish", 3.0),
        ("could", 2.0),
        ("please let", 2.0),
        ("feature", 1.9),
        ("dark mode", 1.9),
        ("download button", 1.8),
        ("keyboard shortcut", 1.8),
        ("folders", 1.7),
        ("remember my filters", 1.7),
        ("saved layouts", 1.7),
        ("local time", 1.6),
        ("available", 1.0),
        ("add", 1.0),
    ],
}

HIGH_URGENCY_EVIDENCE = [
    ("can't log in", 3.2),
    ("cannot log in", 3.2),
    ("invalid credentials", 3.0),
    ("locked", 2.8),
    ("charged", 2.5),
    ("withdrawal", 2.5),
    ("withdraw", 2.5),
    ("withdrew", 2.5),
    ("funds", 2.3),
    ("payout", 2.3),
    ("payment", 2.0),
    ("money", 1.7),
    ("pending", 1.4),
]

LOW_URGENCY_EVIDENCE = [
    ("would be great", 2.6),
    ("tiny wish", 2.6),
    ("i wish", 2.4),
    ("feature", 2.0),
    ("dark mode", 1.8),
    ("could", 1.7),
    ("please let", 1.7),
    ("keyboard shortcut", 1.6),
    ("download button", 1.6),
]


def estimate_classification(text: str, schema: LabelSchema) -> ClassificationEstimate:
    lowered = text.lower()
    words = WORD_RE.findall(lowered)
    category_scores = {
        label: score_matches(lowered, rules)
        for label, rules in CATEGORY_EVIDENCE.items()
        if label in schema.categories
    }

    if not category_scores:
        category = schema.categories[0]
        top_score = 0.0
        second_score = 0.0
        matched = []
    else:
        ranked = sorted(
            category_scores.items(),
            key=lambda item: (item[1][0], item[0]),
            reverse=True,
        )
        category, (top_score, matched) = ranked[0]
        second_score = ranked[1][1][0] if len(ranked) > 1 else 0.0

    if top_score <= 0.0:
        category = "other" if "other" in schema.categories else schema.categories[0]

    urgency, urgency_score, urgency_reason = estimate_urgency(lowered, schema)
    confidence = calculate_confidence(
        top_score=top_score,
        second_score=second_score,
        matched_count=len(matched),
        word_count=len(words),
        urgency_score=urgency_score,
        category_is_fallback=top_score <= 0.0,
    )
    reasoning = build_reasoning(category, matched, top_score, second_score, urgency, urgency_reason, confidence)
    return ClassificationEstimate(
        category=category,
        urgency=urgency,
        confidence=confidence,
        reasoning_summary=reasoning,
    )


def score_matches(text: str, rules: list[tuple[str, float]]) -> tuple[float, list[RuleMatch]]:
    total = 0.0
    matches: list[RuleMatch] = []
    for phrase, weight in rules:
        if phrase in text:
            total += weight
            matches.append(RuleMatch(phrase, weight))
    return total, matches


def estimate_urgency(text: str, schema: LabelSchema) -> tuple[str, float, str]:
    high_score, high_matches = score_matches(text, HIGH_URGENCY_EVIDENCE)
    low_score, low_matches = score_matches(text, LOW_URGENCY_EVIDENCE)

    default = "medium" if "medium" in schema.urgency_levels else schema.urgency_levels[0]
    if "high" in schema.urgency_levels and high_score >= 2.0 and high_score >= low_score:
        return "high", high_score, summarize_matches(high_matches) or "high urgency evidence"
    if "low" in schema.urgency_levels and low_score >= 1.6 and high_score < 2.0:
        return "low", low_score, summarize_matches(low_matches) or "low urgency evidence"
    return default, max(high_score, low_score), "no strong urgency escalation or deferral evidence"


def calculate_confidence(
    top_score: float,
    second_score: float,
    matched_count: int,
    word_count: int,
    urgency_score: float,
    category_is_fallback: bool,
) -> float:
    if category_is_fallback:
        base = 0.46
        if word_count >= 8:
            base += 0.06
        if urgency_score >= 2.0:
            base += 0.03
        return clamp(round(base, 3), 0.35, 0.62)

    evidence_strength = min(top_score / 7.0, 1.0)
    margin = max(top_score - second_score, 0.0)
    margin_strength = min(margin / 4.0, 1.0)
    breadth = min(matched_count / 3.0, 1.0)
    urgency_strength = min(urgency_score / 3.0, 1.0)

    confidence = (
        0.34
        + (0.34 * evidence_strength)
        + (0.20 * margin_strength)
        + (0.07 * breadth)
        + (0.05 * urgency_strength)
    )

    if second_score > 0.0 and second_score / max(top_score, 0.01) >= 0.65:
        confidence -= 0.12
    if word_count < 7:
        confidence -= 0.06
    if matched_count == 1 and top_score < 2.0:
        confidence -= 0.05

    return clamp(round(confidence, 3), 0.35, 0.97)


def summarize_matches(matches: list[RuleMatch], limit: int = 3) -> str:
    if not matches:
        return ""
    ranked = sorted(matches, key=lambda item: item.weight, reverse=True)
    return ", ".join(match.phrase for match in ranked[:limit])


def build_reasoning(
    category: str,
    matches: list[RuleMatch],
    top_score: float,
    second_score: float,
    urgency: str,
    urgency_reason: str,
    confidence: float,
) -> str:
    if matches:
        evidence = summarize_matches(matches)
        margin = round(top_score - second_score, 2)
        return (
            f"Predicted {category} from evidence: {evidence}. "
            f"Category score margin was {margin}; urgency is {urgency} from {urgency_reason}. "
            f"Confidence {confidence:.3f} reflects evidence strength and ambiguity."
        )
    return (
        f"Predicted {category} because no supported category had strong evidence. "
        f"Urgency is {urgency} from {urgency_reason}. "
        f"Confidence {confidence:.3f} is low because this is a fallback classification."
    )


def clamp(value: float, minimum: float, maximum: float) -> float:
    return max(minimum, min(maximum, value))
