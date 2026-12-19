"""Auth and rate-limit tests.

The first block exercises `cerberus.serving.auth` on a tiny app of its own, so it needs no
trained model and always runs. The second block runs the same rules against the real API and
is skipped until the pipeline has produced its artifacts, like the rest of the serving tests.
"""

import sys
from pathlib import Path

import pytest
from fastapi import Depends, FastAPI, Request
from starlette.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cerberus.common.config import BASELINE_MODEL_PATH, CALIBRATOR_PATH
from cerberus.serving import auth
from cerberus.serving.app import DECISION_LAYER_JSON
from cerberus.serving.auth import Caller, SlidingWindowLimiter, rate_limit_llm, require_role

KEY_ENVS = ("CERBERUS_SERVICE_KEYS", "CERBERUS_ANALYST_KEYS", "CERBERUS_ADMIN_KEYS", "CERBERUS_AUTH_REQUIRED")
ANALYST = Depends(require_role("analyst"))


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for name in KEY_ENVS:
        monkeypatch.delenv(name, raising=False)
    auth.llm_limiter.reset()


def _mini_app() -> FastAPI:
    app = FastAPI()

    @app.get("/service", dependencies=[Depends(require_role("service"))])
    def service() -> dict:
        return {"ok": True}

    @app.get("/analyst", dependencies=[ANALYST])
    def analyst() -> dict:
        return {"ok": True}

    @app.get("/admin", dependencies=[Depends(require_role("admin"))])
    def admin() -> dict:
        return {"ok": True}

    @app.get("/llm")
    def llm(request: Request, caller: Caller = ANALYST) -> dict:
        rate_limit_llm(request, caller)
        return {"caller": caller.fingerprint}

    return app


@pytest.fixture
def client():
    return TestClient(_mini_app())


def _keys(monkeypatch, **by_role):
    for role, value in by_role.items():
        monkeypatch.setenv(f"CERBERUS_{role.upper()}_KEYS", value)


# --- open mode ---------------------------------------------------------------------------


def test_open_mode_when_no_keys_are_configured(client):
    assert auth.auth_mode() == "open"
    for path in ("/service", "/analyst", "/admin"):
        assert client.get(path).status_code == 200


# --- 401 / 403 / 200 ---------------------------------------------------------------------


def test_missing_key_is_401_with_challenge(client, monkeypatch):
    _keys(monkeypatch, analyst="a-key")
    r = client.get("/analyst")
    assert r.status_code == 401
    assert r.headers["www-authenticate"] == "Bearer"


def test_wrong_key_is_401_even_if_it_is_a_prefix_of_a_real_one(client, monkeypatch):
    _keys(monkeypatch, analyst="analyst-secret-key")
    assert client.get("/analyst", headers={"X-API-Key": "analyst-secret-ke"}).status_code == 401
    assert client.get("/analyst", headers={"X-API-Key": "analyst-secret-keyX"}).status_code == 401
    assert client.get("/analyst", headers={"X-API-Key": ""}).status_code == 401


def test_each_role_reaches_exactly_what_it_should(client, monkeypatch):
    _keys(monkeypatch, service="svc", analyst="ana", admin="adm")
    expected = {
        "svc": {"/service": 200, "/analyst": 403, "/admin": 403},
        "ana": {"/service": 200, "/analyst": 200, "/admin": 403},
        "adm": {"/service": 200, "/analyst": 200, "/admin": 200},
    }
    for key, routes in expected.items():
        for path, status in routes.items():
            got = client.get(path, headers={"X-API-Key": key}).status_code
            assert got == status, f"{key} -> {path}: expected {status}, got {got}"


def test_403_names_the_role_needed_but_never_echoes_a_key(client, monkeypatch):
    _keys(monkeypatch, service="svc-key-123")
    r = client.get("/admin", headers={"X-API-Key": "svc-key-123"})
    assert r.status_code == 403
    assert "admin" in r.json()["detail"]
    assert "svc-key-123" not in r.text


def test_bearer_header_works_for_prometheus_style_clients(client, monkeypatch):
    _keys(monkeypatch, service="svc")
    assert client.get("/service", headers={"Authorization": "Bearer svc"}).status_code == 200
    assert client.get("/service", headers={"Authorization": "Bearer nope"}).status_code == 401
    assert client.get("/service", headers={"Authorization": "Basic svc"}).status_code == 401


def test_two_keys_per_role_so_a_rotation_has_no_gap(client, monkeypatch):
    _keys(monkeypatch, analyst="old-key, new-key")
    assert client.get("/analyst", headers={"X-API-Key": "old-key"}).status_code == 200
    assert client.get("/analyst", headers={"X-API-Key": "new-key"}).status_code == 200


def test_keys_are_re_read_per_request_so_rotation_needs_no_restart(client, monkeypatch):
    _keys(monkeypatch, analyst="first")
    assert client.get("/analyst", headers={"X-API-Key": "first"}).status_code == 200
    _keys(monkeypatch, analyst="second")
    assert client.get("/analyst", headers={"X-API-Key": "first"}).status_code == 401
    assert client.get("/analyst", headers={"X-API-Key": "second"}).status_code == 200


def test_comparison_is_constant_time_and_does_not_stop_at_a_match(monkeypatch):
    """The property that matters: every configured key is compared, whether or not an
    earlier one matched, so timing does not reveal which role (or how much) was right."""
    calls: list[tuple[bytes, bytes]] = []
    real = auth.hmac.compare_digest

    def counting(a, b):
        calls.append((a, b))
        return real(a, b)

    monkeypatch.setattr(auth.hmac, "compare_digest", counting)
    keys = {"service": ["s1", "s2"], "analyst": ["a1"], "admin": ["d1"]}
    assert auth._role_for("s1", keys) == "service"  # matches the very first key
    assert len(calls) == 4, "must compare against all four keys even after the first matched"
    calls.clear()
    assert auth._role_for("nothing", keys) is None
    assert len(calls) == 4


# --- startup -----------------------------------------------------------------------------


def test_startup_refuses_to_run_open_when_auth_is_required(monkeypatch):
    monkeypatch.setenv("CERBERUS_AUTH_REQUIRED", "1")
    with pytest.raises(RuntimeError, match="no API keys"):
        auth.check_startup()
    monkeypatch.setenv("CERBERUS_ADMIN_KEYS", "k")
    auth.check_startup()  # fine once a key exists


def test_startup_warns_but_runs_when_open_and_not_required(caplog):
    with caplog.at_level("WARNING", logger="cerberus.auth"):
        auth.check_startup()
    assert "authentication is OFF" in caplog.text


# --- rate limiting -----------------------------------------------------------------------


def test_limiter_allows_up_to_the_limit_then_reports_when_a_slot_frees():
    lim = SlidingWindowLimiter(window_seconds=60)
    assert [lim.check("k", 3, now=t) for t in (0, 1, 2)] == [None, None, None]
    wait = lim.check("k", 3, now=10)
    assert wait == pytest.approx(50)  # the oldest call (t=0) leaves the window at t=60
    assert lim.check("k", 3, now=60.1) is None  # window has slid


def test_limiter_counts_each_identity_separately():
    lim = SlidingWindowLimiter(window_seconds=60)
    assert lim.check("a", 1, now=0) is None
    assert lim.check("a", 1, now=1) is not None
    assert lim.check("b", 1, now=1) is None


def test_llm_route_returns_429_with_retry_after(client, monkeypatch):
    monkeypatch.setenv("CERBERUS_LLM_RATE_PER_MIN", "2")
    _keys(monkeypatch, analyst="ana")
    h = {"X-API-Key": "ana"}
    assert client.get("/llm", headers=h).status_code == 200
    assert client.get("/llm", headers=h).status_code == 200
    r = client.get("/llm", headers=h)
    assert r.status_code == 429
    assert int(r.headers["retry-after"]) >= 1


def test_llm_limit_is_per_key_and_one_callers_burst_does_not_lock_out_another(client, monkeypatch):
    monkeypatch.setenv("CERBERUS_LLM_RATE_PER_MIN", "1")
    _keys(monkeypatch, analyst="ana-1,ana-2")
    assert client.get("/llm", headers={"X-API-Key": "ana-1"}).status_code == 200
    assert client.get("/llm", headers={"X-API-Key": "ana-1"}).status_code == 429
    assert client.get("/llm", headers={"X-API-Key": "ana-2"}).status_code == 200


def test_in_open_mode_the_llm_cap_is_one_global_ceiling_on_token_spend(client, monkeypatch):
    monkeypatch.setenv("CERBERUS_LLM_RATE_PER_MIN", "1")
    assert client.get("/llm").status_code == 200
    assert client.get("/llm").status_code == 429


def test_garbage_rate_limit_setting_falls_back_to_the_default(monkeypatch):
    monkeypatch.setenv("CERBERUS_LLM_RATE_PER_MIN", "lots")
    assert auth.llm_rate_limit_per_minute() == 20


# --- the real API ------------------------------------------------------------------------

PIPELINE_READY = BASELINE_MODEL_PATH.exists() and CALIBRATOR_PATH.exists() and DECISION_LAYER_JSON.exists()


@pytest.fixture
def real_client():
    from cerberus.serving.app import app

    with TestClient(app) as c:
        yield c


@pytest.mark.skipif(not PIPELINE_READY, reason="needs the trained pipeline artifacts")
def test_real_api_protects_every_route_but_health(real_client, monkeypatch):
    _keys(monkeypatch, service="svc", analyst="ana", admin="adm")

    health = real_client.get("/health")
    assert health.status_code == 200 and health.json()["auth"] == "enforced"

    protected = [
        ("post", "/score", {"json": {}}),
        ("get", "/metrics", {}),
        ("get", "/audit/recent", {}),
        ("get", "/explain/x", {}),
        ("post", "/dispute/x", {"json": {}}),
        ("post", "/copilot/ring_0", {"json": {"messages": []}}),
        ("post", "/admin/graph-status?status=fresh", {}),
    ]
    for method, path, kw in protected:
        r = getattr(real_client, method)(path, **kw)
        assert r.status_code == 401, f"{method.upper()} {path} answered {r.status_code} without a key"


@pytest.mark.skipif(not PIPELINE_READY, reason="needs the trained pipeline artifacts")
def test_real_api_role_boundaries(real_client, monkeypatch):
    _keys(monkeypatch, service="svc", analyst="ana", admin="adm")
    svc, ana, adm = ({"X-API-Key": k} for k in ("svc", "ana", "adm"))

    assert real_client.get("/metrics", headers=svc).status_code == 200
    assert real_client.get("/audit/recent", headers=svc).status_code == 403  # service cannot read the audit trail
    assert real_client.get("/audit/recent", headers=ana).status_code == 200
    assert real_client.post("/admin/graph-status?status=fresh", headers=ana).status_code == 403
    assert real_client.post("/admin/graph-status?status=fresh", headers=adm).status_code == 200


@pytest.mark.skipif(not PIPELINE_READY, reason="needs the trained pipeline artifacts")
def test_real_api_health_says_open_when_no_keys(real_client):
    assert real_client.get("/health").json()["auth"] == "open"
