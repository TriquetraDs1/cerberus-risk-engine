"""The no-key path: pick tools by keyword and report what they returned.

It does not pretend to understand the question. It exists so a fresh checkout, CI and a
deployment with no API key still show what the engine is doing, with every figure read directly
from the data.
"""

from __future__ import annotations

import json
import re

_TXN = re.compile(r"\b(txn[_-][\w.:-]+)", re.IGNORECASE)
_RING = re.compile(r"\b(detected_\d+)\b", re.IGNORECASE)
_TOPICS = (
    (r"adversar|attack|evasion|evade|harden|red.?team", "adversarial"),
    (r"saving|cost|money", "decision_layer"),
    (r"latency|fast|slow|throughput|p95", "latency"),
    (r"accura|auc|precision|recall|perform|metric|how good", "model"),
)


def plan(question: str, role_tools: list[str]) -> list[tuple[str, dict]]:
    """Which tools answer this question. Pure, so the evaluation set can test it."""
    q = question.lower()
    calls: list[tuple[str, dict]] = []
    if match := _TXN.search(question):
        calls.append(("explain_transaction", {"transaction_id": match.group(1).rstrip(".:-")}))
    elif match := _RING.search(question):
        calls.append(("ring_details", {"ring_id": match.group(1).lower()}))
    elif re.search(r"\breal[- ](card|customer|data|fraud|money|payment|world)|kaggle", q):
        calls.append(("performance_report", {"topic": "real_data"}))
    elif re.search(r"\brings?\b", q) and not re.search(r"how (do|does|is|are)|detect", q):
        calls.append(("list_rings", {}))
    elif re.search(r"doing|happening|today|recent|activity|last (hour|day|week)|decided|how many|blocked|queue|status", q):
        calls.append(("recent_activity", {}))
        # A count wants the count; "what are you doing" also wants what is running. A role that
        # may not see activity still gets the overview.
        if re.search(r"doing|happening|status", q) or "recent_activity" not in role_tools:
            calls.append(("engine_overview", {}))
    elif re.search(r"threshold|model (version|is)|(which|what) (\w+ ){0,2}models?\b|running|loaded|segment", q):
        calls.append(("engine_overview", {}))
    else:
        topic = next((t for pattern, t in _TOPICS if re.search(pattern, q)), None)
        calls.append(("performance_report", {"topic": topic}) if topic else ("search_docs", {"query": question}))
    allowed = [(name, args) for name, args in calls if name in role_tools]
    return allowed or [("search_docs", {"query": question})]


# Internals a person reading raw results does not need. The model still receives them.
_HIDDEN = {
    "generated_at", "reliability_curve", "cost_matrix", "data_is_synthetic", "mean_amount",
    "read_this_first",  # instructions to a model; a person gets in_short instead
}


def _lines(value, indent: int = 0) -> list[str]:
    pad = "  " * indent
    if isinstance(value, dict):
        out = []
        for key, item in value.items():
            if key in _HIDDEN:
                continue
            if isinstance(item, float):
                item = round(item, 4)
            label = key.replace("_", " ")
            if isinstance(item, dict | list) and item:
                out.append(f"{pad}{label}:")
                out += _lines(item, indent + 1)
            else:
                out.append(f"{pad}{label}: {item if item not in ({}, []) else 'none'}")
        return out
    if isinstance(value, list):
        return [
            f"{pad}- " + (", ".join(f"{k} {v}" for k, v in item.items()) if isinstance(item, dict) else str(item))
            for item in value[:10]
        ]
    return [f"{pad}{value}"]


def render(results: list[tuple[str, str]], *, model_failed: bool = False) -> str:
    why = "The language model could not be reached" if model_failed else "No language model is configured"
    parts = [f"{why}, so this is the data itself rather than a written answer."]
    for name, raw in results:
        try:
            data = json.loads(raw)
        except ValueError:
            parts.append(raw[:1500])
            continue
        if name == "search_docs":
            hits = data.get("results", [])
            if not hits:
                parts.append("Nothing in the documentation matches that. Try asking about decisions, rings, "
                             "thresholds, attacks, accuracy or latency.")
            for hit in hits[:2]:
                parts.append(f"From {hit['source']}, \"{hit['section']}\":\n{hit['text'][:600]}")
        else:
            parts.append(f"{name.replace('_', ' ').capitalize()}\n" + "\n".join(_lines(data))[:1800])
    return "\n\n".join(parts)
