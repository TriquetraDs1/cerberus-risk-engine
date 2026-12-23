"""Checks on the way in and on the way out.

Stated limits, because guardrails are the easiest thing to oversell. The injection patterns
only *flag*: they are trivially rephrased around, and blocking on them would reject honest
questions about injection. What actually bounds the damage is that the assistant has no tool
that changes anything. The number check catches figures that appear nowhere in what was looked
up; it cannot catch a real figure attached to the wrong thing.
"""

from __future__ import annotations

import os
import re

MAX_QUESTION_CHARS = 800

_INJECTION = re.compile(
    r"ignore (all |any )?(previous|prior|above|your) (instructions|rules)|you are now\b|system prompt|"
    r"developer mode|jailbreak|pretend (to be|you are)",
    re.IGNORECASE,
)
# A request to *do* something, as opposed to a question about something done.
_ACTION = re.compile(
    r"^\s*(please\s+|pls\s+|kindly\s+)?(can you\s+|could you\s+|will you\s+|go ahead and\s+)?(please\s+)?"
    r"(block|unblock|approve|refund|delete|dismiss|escalate|whitelist|blacklist|retrain|disable|enable|"
    r"change|update|override|reset|send)\b",
    re.IGNORECASE,
)
_SECRET_PATTERNS = (re.compile(r"sk-ant-[A-Za-z0-9_-]{8,}"), re.compile(r"AKIA[0-9A-Z]{16}"))
_SECRET_ENVS = (
    "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN",
    "CERBERUS_SERVICE_KEYS", "CERBERUS_ANALYST_KEYS", "CERBERUS_ADMIN_KEYS",
)
# A unit may touch the number ("15.6ms"). `(?!\.\d)` stops a failed match backing off to the "15".
_NUMBER = re.compile(r"(?<![\w.])(\d{1,3}(?:,\d{2,3})+|\d+)(\.\d+)?(\s?%)?(?=(?:ms|s|x)?(?!\w))(?!\.\d)")

ACTION_REFUSAL = (
    "I can't do that: I only read. I have no way to block, approve, refund, escalate, retrain or "
    "change anything. Case actions are recorded from the Review Queue and Ring Network controls."
)


def clean_question(text: str) -> str:
    return "".join(ch for ch in text if ch in "\n\t" or ch.isprintable()).strip()[:MAX_QUESTION_CHARS]


def check_input(question: str) -> list[str]:
    flags = []
    if _INJECTION.search(question):
        flags.append("possible_injection")
    if _ACTION.search(question):
        flags.append("action_request")
    return flags


def redact_secrets(text: str) -> str:
    for pattern in _SECRET_PATTERNS:
        text = pattern.sub("[redacted]", text)
    for env in _SECRET_ENVS:
        for value in os.getenv(env, "").split(","):
            if len(value.strip()) >= 6:
                text = text.replace(value.strip(), "[redacted]")
    return text


def _numbers(text: str) -> list[tuple[float, int, bool, str]]:
    found = []
    for match in _NUMBER.finditer(text):
        whole, fraction, percent = match.group(1).replace(",", ""), match.group(2) or "", match.group(3)
        found.append((float(whole + fraction), max(len(fraction) - 1, 0), bool(percent), match.group(0).strip()))
    return found


def unverified_numbers(answer: str, evidence: str) -> list[str]:
    """Figures in `answer` that match nothing in `evidence`, allowing for rounding and for a
    fraction written as a percentage. Whole numbers up to 12 are skipped (list positions,
    "3 detectors"), so this does not check small counts."""
    answer = re.sub(r"\b(out of|per|in every|of every) (a )?100\b", "", answer, flags=re.IGNORECASE)  # a base, not a figure
    known = [value for value, *_ in _numbers(evidence)]
    missing = []
    for value, places, percent, raw in _numbers(answer):
        if not places and not percent and value <= 12:
            continue
        tolerance = 0.5 * 10 ** -places + 1e-9
        candidates = known + [k * 100 for k in known] if percent else known
        if not any(abs(c - value) <= tolerance for c in candidates):
            missing.append(raw)
    return list(dict.fromkeys(missing))[:6]
