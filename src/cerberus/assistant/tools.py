"""The assistant's tools. All of them read; none of them writes, and there is deliberately no
tool that blocks, approves, escalates or retrains. A prompt injection has no action to hijack.

Permissions are enforced here, at execution, as well as by only offering a role its own tools:
the model asking for a tool is not the same as the caller being allowed to use it.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

from cerberus.assistant.knowledge import DocIndex
from cerberus.common.config import DASHBOARD_DATA_DIR, REPORTS_DIR
from cerberus.serving.auth import ROLES

MAX_RESULT_CHARS = 9000
AUDIT_SCAN_LIMIT = 5000


@dataclass
class EngineView:
    """What the tools may look at. `model` and `serving` are the API's own loaded objects."""

    model: object
    serving: object
    audit: object
    docs: DocIndex
    reports_dir: Path = REPORTS_DIR
    queue_path: Path = DASHBOARD_DATA_DIR / "queue.json"
    llm_enabled: bool = False


def _read_json(path: Path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _compact(value, depth: int = 0):
    """Shorten a report for a model: cap long lists, round floats, stop at depth."""
    if isinstance(value, dict):
        if depth >= 4:
            return "..."
        return {k: _compact(v, depth + 1) for k, v in value.items()}
    if isinstance(value, list):
        head = [_compact(v, depth + 1) for v in value[:8]]
        return head + [f"... {len(value) - 8} more"] if len(value) > 8 else head
    if isinstance(value, float):
        return round(value, 4)
    return value


def engine_overview(view: EngineView) -> dict:
    model = view.model
    return {
        "model_version_serving": model.model_version,
        "decision_rule": "block if calibrated score >= block threshold, review if >= review threshold, else approve",
        "what_can_change_a_decision": {
            "risk_model": "sets the score, which the thresholds turn into a decision",
            "sequence_model": "can only make a decision stricter (approve to review, review to block), never softer",
            "ring_detector": "never changes the score or decision; adds a reason code and ring id for the reviewer",
            "gnn_second_opinion": "never changes the score or decision; shown beside it for the reviewer",
        },
        "thresholds_by_segment": {
            name: {
                "block": round(cfg["block_threshold"], 4),
                "review": round(cfg["review_threshold"], 4),
                "cost_matrix": cfg.get("cost_matrix"),
            }
            for name, cfg in model.segment_routing.items()
        },
        "ring_lookup_status": view.serving.graph_status,
        "accounts_in_detected_rings": len(model.ring_membership),
        "sequence_model_loaded": getattr(model, "sequence_model", None) is not None,
        "gnn_second_opinion_loaded": bool(getattr(model, "gnn_ring_score", None)),
        "decisions_in_audit_log": len(view.audit.recent(limit=AUDIT_SCAN_LIMIT)),
        "data_is_synthetic": True,
    }


def _rows_since(view: EngineView, hours: float) -> list[dict]:
    cutoff = datetime.now(timezone.utc) - timedelta(hours=hours)
    return [
        r for r in view.audit.recent(limit=AUDIT_SCAN_LIMIT)
        if datetime.fromisoformat(r["scored_at"]) >= cutoff
    ]


def recent_activity(view: EngineView, hours: float = 24) -> dict:
    hours = min(max(float(hours), 0.1), 24 * 90)
    rows = _rows_since(view, hours)
    decisions = Counter(r["decision"] for r in rows)
    return {
        "window_hours": hours,
        "n_scored": len(rows),
        "by_decision": dict(decisions),
        "by_segment": dict(Counter(r["segment"] for r in rows)),
        "amount_blocked": round(sum(r["amount"] for r in rows if r["decision"] == "block"), 2),
        "in_a_detected_ring": sum(1 for r in rows if r["ring_id"]),
        "ring_check_unavailable": sum(1 for r in rows if r["ring_check"] != "ok"),
        "note": "Only transactions this running service scored. A fresh deploy starts empty."
        if not rows else "From the service's audit log.",
    }


_FIELDS = ("transaction_id", "account_id", "segment", "amount", "risk_score", "decision", "ring_id", "scored_at")


def list_decisions(view: EngineView, decision: str | None = None, segment: str | None = None, limit: int = 10) -> dict:
    limit = min(max(int(limit), 1), 20)
    rows = [
        r for r in view.audit.recent(limit=AUDIT_SCAN_LIMIT)
        if (not decision or r["decision"] == decision) and (not segment or r["segment"] == segment)
    ]
    return {
        "matching": len(rows),
        "newest_first": [{k: r[k] for k in _FIELDS} | {"reason_codes": r["reason_codes"]} for r in rows[:limit]],
    }


def explain_transaction(view: EngineView, transaction_id: str) -> dict:
    if transaction_id in _ring_members(view):
        return {"error": "that is a ring id, not a transaction id; call ring_details"}
    record = view.audit.get(transaction_id)
    from_audit = record is not None
    source = "audit log (scored by this running service)"
    if record is None:
        rows = _read_json(view.queue_path) or []
        record = next((r for r in rows if r.get("transaction_id") == transaction_id), None)
        source = "offline demo export: scored in the pipeline, not by this service, so the model may differ from the one now serving"
        if record is None:
            return {"found": False, "transaction_id": transaction_id}
    reasons = record.get("reason_codes") or []
    if isinstance(reasons, str):
        reasons = [c for c in reasons.split(",") if c]
    result = {
        "found": True,
        "source": source,
        **{k: record.get(k) for k in _FIELDS if record.get(k) is not None},
        # Said outright: an absent ring id was read as "in a ring" from the transaction's own name.
        "in_a_detected_ring": bool(record.get("ring_id")),
        "reason_codes": reasons,
        "how_it_was_decided": "By the risk score against the segment's thresholds"
        + (", then made stricter by the sequence model" if any(c.startswith("sequence_model_escalation") for c in reasons) else "")
        + ". Ring membership is context for the reviewer and did not affect the decision.",
    }
    if from_audit:
        # Only for this service's own decisions: the export was scored against other thresholds.
        routing = view.model.segment_routing.get(record["segment"], {})
        result["thresholds"] = {"block": routing.get("block_threshold"), "review": routing.get("review_threshold")}
        result["cost_matrix"] = routing.get("cost_matrix")
    return result


def _ring_members(view: EngineView) -> dict[str, list[str]]:
    rings: dict[str, list[str]] = {}
    for account, ring_id in view.model.ring_membership.items():
        rings.setdefault(ring_id, []).append(account)
    return rings


def list_rings(view: EngineView) -> dict:
    rings = sorted(_ring_members(view).items(), key=lambda kv: len(kv[1]), reverse=True)
    shown = rings[:40]
    return {
        "n_detected_rings": len(rings),
        "largest_first": [{"ring_id": r, "n_accounts": len(m)} for r, m in shown],
        "rings_not_listed_here": len(rings) - len(shown),
    }


def ring_details(view: EngineView, ring_id: str) -> dict:
    members = sorted(_ring_members(view).get(ring_id, []))
    if not members:
        if ring_id.startswith("txn"):
            return {"error": "that is a transaction id, not a ring id; call explain_transaction"}
        return {"found": False, "ring_id": ring_id}
    scored = [r for r in view.audit.recent(limit=AUDIT_SCAN_LIMIT) if r["account_id"] in set(members)]
    return {
        "found": True,
        "ring_id": ring_id,
        "n_accounts": len(members),
        "accounts": members[:40],
        "scored_by_this_service": [{k: r[k] for k in _FIELDS} for r in scored[:15]],
        "caveat": "A detected community is a lead for review, not proof of fraud; see the household false-positive rate.",
    }


REPORTS = {
    "model": "baseline_metrics.json",
    "decision_layer": "decision_layer.json",
    "rings": "ring_detection_report.json",
    "adversarial": "adversarial_hardening_report.json",
    "hardening_audit": "hardening_audit.json",
    "gnn": "gnn_ring_metrics.json",
    "sequence": "sequence_metrics.json",
    "latency": "latency_benchmark.json",
    "real_data": "real_data_point_risk.json",
}


def performance_report(view: EngineView, topic: str) -> dict:
    if topic not in REPORTS:
        return {"error": f"unknown topic; choose one of {sorted(REPORTS)}"}
    name = REPORTS[topic]
    if topic == "decision_layer" and view.model.model_version == "hardened":
        name = "decision_layer_hardened.json"
    data = _read_json(view.reports_dir / name)
    if data is None:
        return {"available": False, "report": name, "note": "This deployment has not generated this report."}
    for part in (data, data.get("louvain_comparison", {})):
        for noisy in ("per_ring_recovery", "coordination_scores"):
            part.pop(noisy, None)
    result = {"report": f"reports/{name}", "measured_offline_on_synthetic_data": True, "data": _compact(data)}
    # read_this_first is addressed to the model. in_short says the same to a person, who sees it in
    # place of read_this_first when no model is available (offline.render).
    if topic == "decision_layer":
        # The saving alone reads as a fact; for the baseline its interval includes zero.
        audit = _read_json(view.reports_dir / "hardening_audit.json") or {}
        which = "bootstrap_hardened" if view.model.model_version == "hardened" else "bootstrap"
        b = audit.get("decision_layer_out_of_sample", {}).get(which)
        if b:
            low, high = round(b["ci95_low_pct"], 1), round(b["ci95_high_pct"], 1)
            result = {
                "read_this_first": f"Quote the overall saving with its 95% interval: {b['point_pct']:.1f}%, {low}% to {high}%. "
                "Give each segment's percentage on its own, with no interval. "
                + ("The interval includes zero, so the saving is NOT established. " if low <= 0 <= high else "")
                + "Answer in percentages only. Costs in data are relative units on synthetic data, not money.",
                "in_short": f"Per-segment thresholds cost {b['point_pct']:.1f}% less than one global threshold on synthetic "
                f"data (95% interval {low}% to {high}%)."
                + (" The interval includes zero, so the saving is not established." if low <= 0 <= high else ""),
                **result,
            }
    if topic == "adversarial":
        # Near-perfect after retraining on the same attacks. Alone, that reads as "catches everything".
        audit = _read_json(view.reports_dir / "hardening_audit.json") or {}
        by_attack = audit.get("leave_one_strategy_out", {}).get("mean", {})
        unseen = {attack: round(r["transfer"]["point_risk_caught"]["mean"], 2) for attack, r in by_attack.items()}
        result = {
            "read_this_first": "The hardened figures in data are for attacks the model WAS trained on. For an attack "
            "type it was never trained on, use share_caught_if_never_trained_on_it.",
            "in_short": "Payments the hardened model still catches under an attack type it never trained on: "
            + (", ".join(f"{attack.replace('_', ' ')} {share:.0%}" for attack, share in unseen.items()) or "not measured")
            + ". The hardened figures below are for attacks it did train on.",
            "share_caught_if_never_trained_on_it": unseen,
            **result,
        }
    if topic == "real_data":
        del result["measured_offline_on_synthetic_data"]
        recipe = data["tested_on_later_payments"]["cerberus_recipe"]
        result = {
            "read_this_first": "There are TWO models. Model A, in this report, was trained on real card payments and "
            "tested on later real card payments, with the same settings as Cerberus. Model B, the one serving "
            "decisions here, was trained on synthetic data and has NEVER been tested on real payments. Say that "
            "these figures are for model A, a separate model. Neither the ring detector nor the attack tests could "
            "be run on this data. Quote tested_on_later_payments, cerberus_recipe: it is the harder and fairer test. "
            "Leave the random split out unless asked. Costs are relative units, not dollars.",
            "in_short": f"Trained and tested on real card payments, the same recipe caught {recipe['frauds_caught']} of "
            f"{recipe['frauds_in_test']} later frauds with {recipe['false_alarms']} false alarms. That is a separate model: the "
            "one serving here was trained on synthetic data and has not been tested on real payments.",
            **result,
        }
    if topic == "gnn":
        result["about_the_perfect_score"] = (
            "The GNN scored a perfect 1.0000 on an earlier, easier dataset. Flagging every account with degree >= 2 "
            "scored the same, so it measured the data, not the GNN. The figures here are from the harder data since."
        )
    if topic == "model" and view.model.model_version == "hardened":
        # baseline_metrics.json describes a model this service is not serving. Lead with the served
        # model's own figures, or the answer quietly describes the wrong one.
        audit = _read_json(view.reports_dir / "hardening_audit.json") or {}
        baseline = result.pop("data")
        result["which_model"] = "The service is serving the HARDENED model. The BASELINE is the older model, for comparison."
        result["hardened_model_now_serving"] = _compact(audit.get("clean_traffic", {}).get("hardened"))
        result["baseline_model_not_serving"] = baseline
    return result


def search_docs(view: EngineView, query: str) -> dict:
    return {
        "results": [
            {"source": c.source, "section": c.heading, "text": c.text}
            for c in view.docs.search(str(query)[:400])
        ]
    }


@dataclass(frozen=True)
class Tool:
    fn: Callable
    min_role: str
    description: str
    properties: dict
    required: tuple[str, ...] = ()


_STR = {"type": "string"}

TOOLS: dict[str, Tool] = {
    "search_docs": Tool(
        search_docs, "service",
        "Search the project's documentation (design, model card, security, training, experiments). Use for how or why "
        "something works, what it cannot do, and anything about the GNN or adversarial training.",
        {"query": _STR}, ("query",),
    ),
    "performance_report": Tool(
        performance_report, "service",
        "Measured offline results: risk-model accuracy (topic model), cost savings overall and by segment "
        "(decision_layer), ring detection and "
        "innocent households flagged (rings), the graph neural network (gnn), speed (latency), attacks it was trained "
        "against (adversarial), attack types it was never trained on plus what hardening costs (hardening_audit), and the "
        "one test on real card payments (real_data).",
        {"topic": {"type": "string", "enum": sorted(REPORTS)}}, ("topic",),
    ),
    "engine_overview": Tool(
        engine_overview, "service",
        "Configuration, not activity: model version, thresholds per merchant segment, which detectors are loaded and what "
        "each can do to a decision.",
        {},
    ),
    "recent_activity": Tool(
        recent_activity, "analyst",
        "What the engine has been doing: counts of transactions scored, blocked, reviewed and approved in the last N hours. "
        "Use for what is happening now, today, how many, and to check a claim about volume.",
        {"hours": {"type": "number", "description": "Look-back window in hours. Default 24."}},
    ),
    "list_decisions": Tool(
        list_decisions, "analyst",
        "Most recent individual decisions, optionally filtered.",
        {
            "decision": {"type": "string", "enum": ["approve", "review", "block"]},
            "segment": _STR,
            "limit": {"type": "integer", "description": "1-20, default 10."},
        },
    ),
    "explain_transaction": Tool(
        explain_transaction, "analyst",
        "Everything recorded about one transaction: score, decision, reason codes, ring, thresholds. Transaction ids start "
        "with txn_, including ones that start with txn_ring_.",
        {"transaction_id": _STR}, ("transaction_id",),
    ),
    "list_rings": Tool(list_rings, "analyst", "The fraud rings the graph detector currently flags.", {}),
    "ring_details": Tool(
        ring_details, "analyst", "Accounts and scored transactions for one detected ring. Ring ids look like detected_12.",
        {"ring_id": _STR}, ("ring_id",),
    ),
}


def allowed_tools(role: str) -> list[str]:
    """Open mode (no API keys configured) gets the analyst set, matching the rest of the API."""
    level = ROLES.index("analyst" if role == "open" else role)
    return [name for name, t in TOOLS.items() if ROLES.index(t.min_role) <= level]


def tool_schemas(role: str) -> list[dict]:
    return [
        {
            "name": name,
            "description": TOOLS[name].description,
            "input_schema": {
                "type": "object",
                "properties": TOOLS[name].properties,
                "required": list(TOOLS[name].required),
                "additionalProperties": False,
            },
        }
        for name in allowed_tools(role)
    ]


def run_tool(view: EngineView, role: str, name: str, arguments: dict) -> tuple[str, bool]:
    """Returns (JSON text, is_error). Never raises: a bad call is reported back to the model."""
    if name not in TOOLS or name not in allowed_tools(role):
        return json.dumps({"error": f"tool {name!r} is not available to this role"}), True
    tool = TOOLS[name]
    if not isinstance(arguments, dict):
        return json.dumps({"error": "arguments must be an object"}), True
    unknown = set(arguments) - set(tool.properties)
    missing = set(tool.required) - set(arguments)
    if unknown or missing:
        return json.dumps({"error": f"bad arguments; unknown={sorted(unknown)} missing={sorted(missing)}"}), True
    try:
        text = json.dumps(tool.fn(view, **arguments), default=str)
    except Exception as exc:  # noqa: BLE001 - a tool bug must not take the request down
        return json.dumps({"error": f"tool failed: {type(exc).__name__}"}), True
    if len(text) > MAX_RESULT_CHARS:
        text = text[:MAX_RESULT_CHARS] + " ...[truncated]"
    return text, False
