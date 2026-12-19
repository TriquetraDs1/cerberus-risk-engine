#!/usr/bin/env python
"""Measure `/score` latency and throughput.

`docs/ARCHITECTURE.md` section 1 sets a non-functional requirement of sub-200 ms per
transaction. Until this script, nothing had measured it — and the request path is not
light: it computes features, scores a LightGBM booster, a calibrator, SHAP reason codes,
(when loaded) a GRU and a GNN, then writes a SQLite audit row.

By default the script spawns its own single-worker uvicorn on a free port, so the run is
reproducible from a clean checkout. Point it at a deployed instance with `--url` instead.

What this is not: a production load test. One uvicorn worker, one laptop, a client on the
same machine competing for the same CPU, synthetic traffic, a warm process. The numbers
describe this code on this hardware, and the output records which hardware.

Usage:
    python scripts/benchmark_score.py
    python scripts/benchmark_score.py --requests 1000 --concurrency 1 4 8
    python scripts/benchmark_score.py --url https://your-host     # no spawn
"""

import argparse
import json
import os
import platform
import socket
import statistics
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cerberus.common.config import REPORTS_DIR  # noqa: E402
from cerberus.data.synthetic_rings import SEGMENTS  # noqa: E402

LATENCY_REPORT_JSON = REPORTS_DIR / "latency_benchmark.json"
TARGET_MS = 200.0


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def make_payloads(n: int, seed: int, n_accounts: int = 400) -> list[dict]:
    """Synthetic requests spread over a pool of accounts, so the in-process velocity
    history actually fills and the per-account features are exercised, rather than every
    request being a cold first-seen account."""
    rng = np.random.default_rng(seed)
    base = datetime(2026, 6, 1, tzinfo=timezone.utc).replace(tzinfo=None)
    out = []
    for i in range(n):
        acct = int(rng.integers(0, n_accounts))
        out.append(
            {
                "transaction_id": f"bench_{seed}_{i}",
                "account_id": f"bench_acct_{acct}",
                "device_id": f"bench_dev_{acct}",
                "ip": f"10.0.{acct % 250}.{acct % 200}",
                "card_fingerprint": f"bench_card_{acct}",
                "amount": round(float(rng.lognormal(5.2, 1.0)), 2),
                "timestamp": (base + timedelta(seconds=i * 7)).isoformat(),
                "segment": str(rng.choice(SEGMENTS)),
            }
        )
    return out


def _pct(values: list[float], q: float) -> float:
    return float(np.percentile(values, q))


def summarize(latencies_ms: list[float], wall_s: float) -> dict:
    return {
        "n": len(latencies_ms),
        "p50_ms": round(_pct(latencies_ms, 50), 1),
        "p95_ms": round(_pct(latencies_ms, 95), 1),
        "p99_ms": round(_pct(latencies_ms, 99), 1),
        "mean_ms": round(statistics.fmean(latencies_ms), 1),
        "max_ms": round(max(latencies_ms), 1),
        "throughput_rps": round(len(latencies_ms) / wall_s, 1),
    }


def run_level(client_factory, payloads: list[dict], concurrency: int) -> dict:
    """Send every payload at the given concurrency; latency is measured per request on the
    client, so it includes serialisation and the loopback hop."""
    errors = 0

    def one(payload: dict) -> float | None:
        nonlocal errors
        with client_factory() as client:
            t0 = time.perf_counter()
            r = client.post("/score", json=payload)
            dt = (time.perf_counter() - t0) * 1000
        if r.status_code != 200:
            errors += 1
            return None
        return dt

    t0 = time.perf_counter()
    if concurrency == 1:
        # one persistent connection: the honest single-caller case, no connect cost per call
        with client_factory() as client:
            lat = []
            for p in payloads:
                s = time.perf_counter()
                r = client.post("/score", json=p)
                if r.status_code == 200:
                    lat.append((time.perf_counter() - s) * 1000)
                else:
                    errors += 1
    else:
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            lat = [x for x in pool.map(one, payloads) if x is not None]
    wall = time.perf_counter() - t0
    out = summarize(lat, wall)
    out["concurrency"] = concurrency
    out["errors"] = errors
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default=None, help="benchmark an existing deployment instead of spawning one")
    ap.add_argument("--requests", type=int, default=600, help="requests per concurrency level")
    ap.add_argument("--warmup", type=int, default=60)
    ap.add_argument("--concurrency", type=int, nargs="+", default=[1, 4, 8])
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args()

    proc = None
    url = args.url
    if url is None:
        port = _free_port()
        url = f"http://127.0.0.1:{port}"
        env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
        # A throwaway audit DB keeps the benchmark from writing thousands of fake rows
        # into the real one.
        env["CERBERUS_AUDIT_DB"] = str(ROOT / "data" / "processed" / "audit_benchmark.db")
        proc = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "cerberus.serving.app:app", "--port", str(port), "--log-level", "warning"],
            cwd=ROOT,
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

    def client_factory():
        return httpx.Client(base_url=url, timeout=30.0)

    try:
        deadline = time.time() + 90
        health = None
        while time.time() < deadline:
            try:
                with client_factory() as c:
                    r = c.get("/health")
                    if r.status_code == 200:
                        health = r.json()
                        break
            except httpx.HTTPError:
                pass
            time.sleep(0.5)
        if health is None:
            raise SystemExit("Server did not become healthy within 90s.")

        warm = make_payloads(args.warmup, args.seed + 1)
        with client_factory() as c:
            sample = None
            for p in warm:
                r = c.post("/score", json=p)
                sample = r.json() if r.status_code == 200 else sample

        components = {
            "model_version": health.get("model_version"),
            "sequence_model_loaded": bool(sample and sample.get("sequence_score") is not None),
            "gnn_loaded": bool(sample and sample.get("gnn_ring_score") is not None),
        }
        print(f"Target: {url}   {components}")

        levels = []
        for conc in args.concurrency:
            # fresh payloads per level so no level replays another's accounts/timestamps
            payloads = make_payloads(args.requests, args.seed + 100 * conc)
            res = run_level(client_factory, payloads, conc)
            levels.append(res)
            verdict = "within" if res["p95_ms"] <= TARGET_MS else "ABOVE"
            print(
                f"  concurrency {conc:>2}: p50 {res['p50_ms']:>6.1f}  p95 {res['p95_ms']:>6.1f}  "
                f"p99 {res['p99_ms']:>6.1f} ms   {res['throughput_rps']:>6.1f} req/s   "
                f"errors {res['errors']}   (p95 {verdict} the {TARGET_MS:.0f} ms target)"
            )
    finally:
        if proc is not None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "target_p95_ms": TARGET_MS,
        "components": components,
        "levels": levels,
        "environment": {
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
            "python": platform.python_version(),
            "server": "uvicorn, 1 worker, same machine as the client" if args.url is None else "remote deployment",
            "requests_per_level": args.requests,
            "warmup_requests": args.warmup,
        },
        "limitations": [
            "One uvicorn worker, and the load generator shares the machine and its CPU. "
            "Concurrency levels above 1 mostly measure queueing in a single-process server.",
            "Synthetic traffic from a 400-account pool; a warm process. Cold-start latency "
            "(model load, first-request JIT) is excluded.",
            "Includes everything in the request path: feature computation, booster, calibrator, "
            "SHAP reason codes, optional GRU and GNN, and a SQLite audit write.",
            "Client-side wall time including the loopback hop, not server-side handler time.",
        ],
    }
    LATENCY_REPORT_JSON.write_text(json.dumps(report, indent=2))
    print(f"\nWrote {LATENCY_REPORT_JSON}")


if __name__ == "__main__":
    main()
