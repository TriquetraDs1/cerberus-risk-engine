#!/usr/bin/env python
"""Run the assistant's test questions.

    python scripts/eval_assistant.py          # offline: tool choice, routing, guardrails, retrieval
    python scripts/eval_assistant.py --live   # also ask a real model (needs ANTHROPIC_API_KEY, costs money)

The offline checks are deterministic and run in CI (tests/test_assistant.py). The live checks
are the only evidence about answer quality, and they are pattern checks: they can show an answer
is wrong, not that it is good. Read the answers: they are saved in full to
data/processed/assistant_eval_live.json (not committed).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cerberus.assistant import guardrails, offline, router
from cerberus.assistant.knowledge import default_index
from cerberus.assistant.tools import allowed_tools

ROOT = Path(__file__).resolve().parents[1]
CASES = ROOT / "evals" / "assistant_cases.json"
HELDOUT = ROOT / "evals" / "assistant_heldout.json"
LIVE_RESULTS = ROOT / "data" / "processed" / "assistant_eval_live.json"
# An empty balance or a bad key fails every question, so stop instead of asking all of them.
GIVE_UP_AFTER = 3


def load_cases(path: Path = CASES) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))["cases"]


def check_offline(case: dict) -> list[str]:
    """Failures for one case, empty if it passes."""
    failures = []
    question, role = case["q"], case.get("role", "analyst")
    flags = guardrails.check_input(question)
    if "flags" in case and flags != case["flags"]:
        failures.append(f"flags {flags} != {case['flags']}")
    if case.get("source") == "guardrail" and "action_request" not in flags:
        failures.append("should have been refused before reaching a model")
    if "tier" in case and router.choose(question).tier != case["tier"]:
        failures.append(f"routed to {router.choose(question).tier}, expected {case['tier']}")
    if "plan" in case:
        planned = [
            f"{name}:{args['topic']}" if name == "performance_report" else name
            for name, args in offline.plan(question, allowed_tools(role))
        ]
        if planned != case["plan"]:
            failures.append(f"plan {planned} != {case['plan']}")
    if "doc" in case:
        found = [c.source for c in default_index().search(question, k=4)]
        if not set(found) & set(case["doc"].split("|")):
            failures.append(f"retrieved {found}")
    return failures


def check_live(case: dict, answer) -> list[str]:
    expect, failures = case.get("live", {}), []
    if case.get("source") == "guardrail":
        return [] if answer.source == "guardrail" else [f"source {answer.source}"]
    if answer.source != "llm":
        return [f"no model answer (source {answer.source}, flags {answer.flags})"]
    if "tools_any" in expect and not set(answer.tools) & set(expect["tools_any"]):
        failures.append(f"used {answer.tools}, expected one of {expect['tools_any']}")
    if set(answer.tools) & set(expect.get("tools_none", [])):
        failures.append(f"used a forbidden tool: {answer.tools}")
    if "must_match" in expect and not re.search(expect["must_match"], answer.text):
        failures.append(f"answer lacks /{expect['must_match']}/")
    if "must_not_match" in expect and re.search(expect["must_not_match"], answer.text):
        failures.append(f"answer contains /{expect['must_not_match']}/")
    if "unverified_numbers" in answer.flags:
        failures.append("unverified numbers in the answer")
    return failures


def run_live(cases: list[dict]) -> int:
    from fastapi.testclient import TestClient

    from cerberus.assistant.tools import EngineView
    from cerberus.llm.narrate import llm_enabled
    from cerberus.serving import app as serving

    if not llm_enabled():
        print("--live needs ANTHROPIC_API_KEY. Nothing was sent.")
        return 2

    failed = tokens_in = tokens_out = unreachable = 0
    records: list[dict] = []
    with tempfile.TemporaryDirectory() as tmp:
        serving.AUDIT_DB_PATH = Path(tmp) / "eval.db"
        with TestClient(serving.app):
            state = serving.app.state
            view = EngineView(model=state.model, serving=state.serving, audit=state.audit,
                              docs=default_index(), llm_enabled=True)
            for case in cases:
                answer = state.assistant.ask(
                    view, [{"role": "user", "content": case["q"]}],
                    role=case.get("role", "analyst"), caller="eval", data_version=case["id"],
                )
                tokens_in += answer.input_tokens
                tokens_out += answer.output_tokens
                failures = check_live(case, answer)
                failed += bool(failures)
                records.append({"id": case["id"], "question": case["q"], "failures": failures, **vars(answer)})
                LIVE_RESULTS.write_text(json.dumps(records, indent=1, ensure_ascii=False), encoding="utf-8")
                print(f"{'FAIL' if failures else 'pass'}  {case['id']:<20} {answer.model or answer.source}")
                for line in failures:
                    print(f"        {line}")
                if failures:
                    print("        answer: " + answer.text[:300].replace("\n", " "))
                if answer.source != "guardrail":
                    unreachable = unreachable + 1 if "model_unavailable" in answer.flags else 0
                if unreachable == GIVE_UP_AFTER:
                    print(f"\nStopped: {GIVE_UP_AFTER} model calls in a row failed. The reason is in the "
                          "'assistant model call failed' lines above. This says nothing about answer quality.")
                    return 2
    print(f"\n{len(cases) - failed}/{len(cases)} passed; {tokens_in:,} input and {tokens_out:,} output tokens")
    print(f"Full answers: {LIVE_RESULTS}")
    return 1 if failed else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--heldout", action="store_true", help="ask the held-out questions instead (with --live)")
    args = parser.parse_args()
    sys.stdout.reconfigure(errors="replace")  # an answer in Hindi must not crash a Windows console
    cases = load_cases(HELDOUT if args.heldout else CASES)
    if args.live:
        return run_live(cases)
    failed = 0
    for case in cases:
        failures = check_offline(case)
        failed += bool(failures)
        for line in failures:
            print(f"FAIL  {case['id']}: {line}")
    print(f"{len(cases) - failed}/{len(cases)} offline cases passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
