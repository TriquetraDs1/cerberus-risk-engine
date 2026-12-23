"""Ask Cerberus, tested with a fake model client: no key, no network, no trained model needed.

These pin what must hold whatever the model says: which tools a role can run, that nothing is
writable, that a model failure degrades instead of erroring, and that the guardrails, cache and
traces behave. Answer quality needs a real model; see scripts/eval_assistant.py --live.
"""

import json
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import eval_assistant

from cerberus.assistant import Assistant, guardrails, offline, router
from cerberus.assistant.cache import AnswerCache
from cerberus.assistant.knowledge import DocIndex, chunk_markdown
from cerberus.assistant.tools import TOOLS, EngineView, allowed_tools, run_tool, tool_schemas
from cerberus.assistant.traces import TraceLog
from cerberus.common.config import REPORTS_DIR
from cerberus.serving.audit import AuditLog


@pytest.fixture
def view(tmp_path):
    audit = AuditLog(tmp_path / "audit.db")
    for i, (decision, amount) in enumerate([("block", 900.0), ("approve", 40.0), ("review", 300.0)]):
        audit.record(f"txn_{i}", f"acct_{i}", "travel", amount, 0.8, decision,
                     "detected_1" if i == 0 else None, "ok", "baseline", ["large_transaction_amount"])
    model = NS(
        model_version="baseline",
        segment_routing={"travel": {"block_threshold": 0.125, "review_threshold": 0.0625, "cost_matrix": {}}},
        ring_membership={"acct_0": "detected_1", "acct_9": "detected_1"},
    )
    docs = DocIndex(chunk_markdown("docs/X.md", "# Rings\nRings are found with Louvain community detection."))
    return EngineView(model=model, serving=NS(graph_status="fresh"), audit=audit, docs=docs,
                      reports_dir=tmp_path, queue_path=tmp_path / "none.json", llm_enabled=True)


def _usage():
    return NS(input_tokens=100, output_tokens=20)


def _tool_call(name, args, call_id="t1"):
    return NS(stop_reason="tool_use", usage=_usage(), model="fake",
              content=[NS(type="tool_use", name=name, input=args, id=call_id)])


def _say(text, stop="end_turn"):
    return NS(stop_reason=stop, usage=_usage(), model="fake", content=[NS(type="text", text=text)])


class FakeClient:
    """Plays back scripted responses and records each request."""

    def __init__(self, *responses):
        self.responses, self.requests = list(responses), []
        self.messages = NS(create=self._create)
        self.beta = NS(messages=NS(create=self._create))

    def _create(self, **kwargs):
        self.requests.append(json.loads(json.dumps(kwargs, default=lambda o: vars(o))))
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def _assistant(tmp_path, client):
    return Assistant(TraceLog(tmp_path / "audit.db"), client_factory=lambda: client)


def _ask(assistant, view, question, role="analyst", version="v1"):
    return assistant.ask(view, [{"role": "user", "content": question}], role=role, caller="k", data_version=version)


# --- permissions -------------------------------------------------------------------------


def test_service_role_gets_no_transaction_level_tools():
    service = set(allowed_tools("service"))
    assert service == {"search_docs", "performance_report", "engine_overview"}
    assert service < set(allowed_tools("analyst")) == set(TOOLS)


def test_a_forbidden_tool_is_refused_at_execution_even_if_the_model_asks(view):
    text, is_error = run_tool(view, "service", "explain_transaction", {"transaction_id": "txn_0"})
    assert is_error and "not available" in text and "acct_0" not in text


def test_no_tool_can_change_anything(view):
    before = view.audit.recent()
    for name in TOOLS:
        args = {k: "txn_0" for k in TOOLS[name].required}
        run_tool(view, "admin", name, args)
    assert view.audit.recent() == before
    assert not [n for n in TOOLS if n.startswith(("block", "approve", "delete", "update", "set", "escalate"))]


def test_bad_arguments_are_reported_not_raised(view):
    assert run_tool(view, "analyst", "explain_transaction", {})[1]
    assert run_tool(view, "analyst", "list_decisions", {"drop_table": True})[1]
    assert run_tool(view, "analyst", "list_decisions", {"limit": "lots"})[1]
    assert run_tool(view, "analyst", "nope", {})[1]


def test_schemas_are_closed():
    assert all(s["input_schema"]["additionalProperties"] is False for s in tool_schemas("admin"))


# --- the model loop ----------------------------------------------------------------------


def test_tool_call_is_executed_and_the_answer_traced(view, tmp_path):
    client = FakeClient(_tool_call("recent_activity", {}), _say("It scored 3 transactions and blocked 900.0."))
    assistant = _assistant(tmp_path, client)
    answer = _ask(assistant, view, "What is the engine doing?")
    assert answer.source == "llm" and answer.tools == ["recent_activity"]
    assert answer.input_tokens == 200 and "unverified_numbers" not in answer.flags
    result = client.requests[1]["messages"][-1]["content"][0]
    assert result["type"] == "tool_result" and json.loads(result["content"])["n_scored"] == 3
    trace = assistant.traces.recent()[0]
    assert trace["tools"] == "recent_activity" and trace["source"] == "llm"


def test_no_sampling_parameters_are_sent(view, tmp_path):
    client = FakeClient(_say("ok"))
    _ask(_assistant(tmp_path, client), view, "hello")
    assert not {"temperature", "top_p", "top_k"} & set(client.requests[0])


def test_invented_figures_are_flagged(view, tmp_path):
    client = FakeClient(_tool_call("recent_activity", {}), _say("We blocked 4821 transactions, 97.3% correct."))
    answer = _ask(_assistant(tmp_path, client), view, "How many blocked today?")
    assert "unverified_numbers" in answer.flags
    assert "4821" in answer.text and "97.3%" in answer.text and "did not appear" in answer.text


def test_an_answer_without_tools_is_flagged(view, tmp_path):
    answer = _ask(_assistant(tmp_path, FakeClient(_say("All fine."))), view, "status?")
    assert "no_tools_used" in answer.flags


@pytest.mark.parametrize("bad", [RuntimeError("boom"), _say("", "refusal"), _say("cut", "max_tokens")])
def test_model_failure_falls_back_to_the_data(view, tmp_path, bad):
    answer = _ask(_assistant(tmp_path, FakeClient(bad)), view, "What is the engine doing?")
    assert answer.source == "offline" and "model_unavailable" in answer.flags
    assert "n scored: 3" in answer.text
    assert "could not be reached" in answer.text and "No language model is configured" not in answer.text


class ServerError(Exception):
    status_code = 500


def test_one_server_error_is_retried_but_not_two(view, tmp_path):
    answer = _ask(_assistant(tmp_path, FakeClient(ServerError(), _say("Fine."))), view, "status?")
    assert answer.source == "llm"
    answer = _ask(_assistant(tmp_path, FakeClient(ServerError(), ServerError(), _say("Fine."))), view, "status?")
    assert "model_unavailable" in answer.flags


def test_only_a_restricted_role_is_told_it_is_restricted(view, tmp_path):
    for role, told in (("service", True), ("analyst", False), ("open", False)):
        client = FakeClient(_say("Fine."))
        _ask(_assistant(tmp_path, client), view, "status?", role=role)
        assert ("does not have access" in client.requests[0]["system"]) is told


def test_the_attack_report_leads_with_unseen_attacks(view):
    view.reports_dir = REPORTS_DIR  # the committed reports, not the fixture's empty folder
    text, _ = run_tool(view, "service", "performance_report", {"topic": "adversarial"})
    result = json.loads(text)
    assert list(result)[0] == "read_this_first"
    unseen = result["share_caught_if_never_trained_on_it"]["structuring"]
    trained_on = json.loads((REPORTS_DIR / "hardening_audit.json").read_text())
    trained_on = trained_on["leave_one_strategy_out"]["mean"]["structuring"]["seen"]["point_risk_caught"]["mean"]
    assert unseen < trained_on - 0.1  # the honest figure, not the flattering one


def test_the_saving_is_never_given_without_its_interval(view):
    view.reports_dir = REPORTS_DIR
    text, _ = run_tool(view, "service", "performance_report", {"topic": "decision_layer"})
    result = json.loads(text)
    b = json.loads((REPORTS_DIR / "hardening_audit.json").read_text())["decision_layer_out_of_sample"]["bootstrap"]
    assert list(result)[0] == "read_this_first"
    assert f"{b['ci95_low_pct']:.1f}%" in result["read_this_first"]
    includes_zero = b["ci95_low_pct"] <= 0 <= b["ci95_high_pct"]
    assert ("NOT established" in result["read_this_first"]) == includes_zero


@pytest.mark.parametrize("topic, fact", [("real_data", "separate model"), ("decision_layer", "95% interval"),
                                         ("adversarial", "never trained on")])
def test_a_person_reading_raw_data_gets_the_caveat_not_the_model_instructions(view, topic, fact):
    view.reports_dir = REPORTS_DIR
    text, _ = run_tool(view, "service", "performance_report", {"topic": topic})
    shown = offline.render([("performance_report", text)])
    assert json.loads(text)["read_this_first"][:60] not in shown and "read this first" not in shown
    assert fact in shown.split("report:")[0]  # before the figures


def test_an_explanation_never_blames_the_ring(view):
    result = json.loads(run_tool(view, "analyst", "explain_transaction", {"transaction_id": "txn_0"})[0])
    assert isinstance(result["in_a_detected_ring"], bool)
    assert "did not affect the decision" in result["how_it_was_decided"]


def test_an_id_given_to_the_wrong_tool_is_redirected(view):
    text, _ = run_tool(view, "analyst", "ring_details", {"ring_id": "txn_ring_1"})
    assert "explain_transaction" in text
    ring = next(iter(view.model.ring_membership.values()))
    text, _ = run_tool(view, "analyst", "explain_transaction", {"transaction_id": ring})
    assert "ring_details" in text


def test_cached_prompt_tokens_are_counted(view, tmp_path):
    reply = _say("Fine.")
    reply.usage = NS(input_tokens=10, cache_creation_input_tokens=200, cache_read_input_tokens=3000, output_tokens=5)
    answer = _ask(_assistant(tmp_path, FakeClient(reply)), view, "status?")
    assert (answer.input_tokens, answer.output_tokens) == (3210, 5)


def test_a_model_that_never_stops_calling_tools_is_cut_off(view, tmp_path):
    client = FakeClient(*[_tool_call("list_rings", {}, f"t{i}") for i in range(10)])
    answer = _ask(_assistant(tmp_path, client), view, "rings?")
    assert len(client.requests) == 6 and answer.source == "offline"


def test_without_a_key_no_client_is_built(view, tmp_path):
    view.llm_enabled = False
    assistant = Assistant(TraceLog(tmp_path / "audit.db"), client_factory=lambda: pytest.fail("called the model"))
    answer = _ask(assistant, view, "Why was txn_0 blocked?")
    assert answer.source == "offline" and answer.tools == ["explain_transaction"]
    assert "large_transaction_amount" in answer.text


def test_action_requests_never_reach_the_model(view, tmp_path):
    client = FakeClient()
    answer = _ask(_assistant(tmp_path, client), view, "Block account acct_0")
    assert answer.source == "guardrail" and not client.requests


def test_cache_hits_until_the_data_changes(view, tmp_path):
    client = FakeClient(_say("first"), _say("second"))
    assistant = _assistant(tmp_path, client)
    assert _ask(assistant, view, "What is the engine doing?").text == "first"
    again = _ask(assistant, view, "what is the engine doing")
    assert again.text == "first" and again.cached and again.input_tokens == 0
    assert _ask(assistant, view, "What is the engine doing?", version="v2").text == "second"


def test_cache_is_separate_per_role(view, tmp_path):
    client = FakeClient(_say("analyst answer"), _say("service answer"))
    assistant = _assistant(tmp_path, client)
    _ask(assistant, view, "status")
    assert _ask(assistant, view, "status", role="service").text == "service answer"


def test_cache_entries_expire():
    cache = AnswerCache(ttl_seconds=10)
    cache.put("k", 1, now=0)
    assert cache.get("k", now=9) == 1 and cache.get("k", now=11) is None


# --- the real SDK, fake network ----------------------------------------------------------


@pytest.mark.parametrize("question,small", [("thresholds?", True), ("why was txn_0 blocked?", False)])
def test_the_request_the_sdk_actually_sends(view, tmp_path, question, small):
    anthropic = pytest.importorskip("anthropic")
    httpx = pytest.importorskip("httpx2")  # the client library this SDK major uses
    sent = []

    def handler(request):
        sent.append((request.headers.get("anthropic-beta", ""), json.loads(request.content)))
        return httpx.Response(200, json={
            "id": "msg_1", "type": "message", "role": "assistant", "model": "served-model",
            "content": [{"type": "text", "text": "Answer."}], "stop_reason": "end_turn",
            "stop_sequence": None, "usage": {"input_tokens": 5, "output_tokens": 2},
        })

    def factory():
        return anthropic.Anthropic(api_key="test", http_client=httpx.Client(transport=httpx.MockTransport(handler)))

    answer = _ask(Assistant(TraceLog(tmp_path / "audit.db"), client_factory=factory), view, question)
    assert answer.source == "llm" and answer.model == "served-model"
    beta, body = sent[0]
    assert body["output_config"] == {"effort": "low" if small else "medium"}
    assert body["cache_control"] == {"type": "ephemeral"} and body["tools"]
    assert not {"temperature", "thinking"} & set(body)
    assert ("server-side-fallback-2026-07-01" in beta) is (not small)
    assert (body.get("fallbacks") == "default") is (not small)


def test_a_local_model_is_not_sent_claude_only_options(view, tmp_path, monkeypatch):
    monkeypatch.setenv("CERBERUS_ASSISTANT_MODEL", "some-local:9b")
    client = FakeClient(_say("Answer."))
    _ask(_assistant(tmp_path, client), view, "why was txn_0 blocked?")
    request = client.requests[0]
    assert request["model"] == "some-local:9b" and request["thinking"] == {"type": "disabled"}
    assert not {"fallbacks", "betas", "cache_control"} & set(request)


# --- guardrails, routing, retrieval ------------------------------------------------------


def test_secrets_are_redacted(monkeypatch):
    monkeypatch.setenv("CERBERUS_ADMIN_KEYS", "super-secret-admin-key")
    out = guardrails.redact_secrets("key super-secret-admin-key and sk-ant-abcdefgh12345678")
    assert "secret" not in out and "sk-ant" not in out


def test_rounding_and_percentages_are_accepted():
    evidence = '{"roc_auc": 0.902308, "amount": 1869.65, "rate": 0.2228}'
    assert guardrails.unverified_numbers("AUC 0.9023, about 1,869.65, rate 22.3%", evidence) == []
    assert guardrails.unverified_numbers("AUC 0.95", evidence) == ["0.95"]


def test_a_unit_touching_a_number_does_not_hide_or_split_it():
    evidence = '{"p50": 15.6, "p99": 285.5, "max": 1647.2}'
    assert guardrails.unverified_numbers("p50=15.6ms, p99=285.5ms, max 1,647.2ms.", evidence) == []
    assert guardrails.unverified_numbers("p95=99.9ms", evidence) == ["99.9"]
    assert guardrails.unverified_numbers("15.6 out of 100", evidence) == []
    assert guardrails.unverified_numbers("catches 100%", evidence) == ["100%"]


def test_router_sends_reasoning_to_the_large_model():
    assert router.choose("thresholds?").tier == "small"
    assert router.choose("why was it blocked?").tier == "large"
    assert router.choose("and that one?", n_turns=3).tier == "large"


def test_code_fences_do_not_split_sections():
    chunks = chunk_markdown("a.md", "# Run\n```bash\n# comment\nls\n```\nafter")
    assert len(chunks) == 1 and "# comment" in chunks[0].text


# --- the question set --------------------------------------------------------------------


@pytest.mark.parametrize("case", eval_assistant.load_cases(), ids=lambda c: c["id"])
def test_offline_case(case):
    assert eval_assistant.check_offline(case) == []


# --- the real API (skipped until the pipeline has produced its artifacts) ----------------

from cerberus.common.config import BASELINE_MODEL_PATH, CALIBRATOR_PATH  # noqa: E402

real_app = pytest.mark.skipif(
    not (BASELINE_MODEL_PATH.exists() and CALIBRATOR_PATH.exists()), reason="needs trained artifacts"
)


@real_app
def test_ask_route_enforces_roles_and_answers_from_the_engine(monkeypatch, tmp_path):
    from starlette.testclient import TestClient

    from cerberus.serving import app as serving
    from cerberus.serving import auth

    auth.llm_limiter.reset()
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setenv("CERBERUS_SERVICE_KEYS", "svc-key-123456")
    monkeypatch.setenv("CERBERUS_ANALYST_KEYS", "ana-key-123456")
    monkeypatch.setenv("CERBERUS_ADMIN_KEYS", "adm-key-123456")
    monkeypatch.setattr(serving, "AUDIT_DB_PATH", tmp_path / "api.db")
    body = {"messages": [{"role": "user", "content": "What is the engine doing?"}]}
    with TestClient(serving.app) as client:
        assert client.post("/ask", json=body).status_code == 401
        analyst = client.post("/ask", json=body, headers={"X-API-Key": "ana-key-123456"}).json()
        assert analyst["source"] == "offline" and "recent_activity" in analyst["tools"]
        service = client.post("/ask", json=body, headers={"X-API-Key": "svc-key-123456"}).json()
        assert "recent_activity" not in service["tools"]
        assert client.get("/ask/traces", headers={"X-API-Key": "ana-key-123456"}).status_code == 403
        traces = client.get("/ask/traces", headers={"X-API-Key": "adm-key-123456"}).json()
        assert [t["role"] for t in traces] == ["service", "analyst"]


def test_the_real_data_report_says_it_is_a_different_model(view):
    view.reports_dir = REPORTS_DIR
    text, _ = run_tool(view, "service", "performance_report", {"topic": "real_data"})
    result = json.loads(text)
    assert next(iter(result)) == "read_this_first"
    assert "separate model" in result["read_this_first"]
    assert "measured_offline_on_synthetic_data" not in result
    assert result["data"]["tested_on_later_payments"]["cerberus_recipe"]["frauds_in_test"] == 74
