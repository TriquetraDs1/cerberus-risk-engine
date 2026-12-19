# `/score` performance

`docs/ARCHITECTURE.md` §1 sets a requirement of sub-200 ms scoring. It went unmeasured until
`scripts/benchmark_score.py`. This is what it found.

## Method

The script spawns its own single-worker `uvicorn`, warms it with 60 requests, then sends 600
synthetic requests per concurrency level from a pool of 400 accounts (so the in-process velocity
history fills and per-account features are exercised). Latency is client-side wall time, including
the loopback hop. The request path is everything the API does: feature computation, the hardened
LightGBM booster, the calibrator, SHAP reason codes, the GRU sequence model, the GNN lookup, and
a SQLite audit write. All of those were loaded in these runs.

```bash
python scripts/benchmark_score.py      # writes reports/latency_benchmark.json
```

Hardware: Windows 11, 8 logical CPUs, Python 3.10. The load generator shares the machine and the
CPU with the server.

## Results

Single caller, one persistent connection: **p50 7.5–8.3 ms, p95 8.0–9.0 ms, p99 8.5–17 ms**, about
117–130 req/s. Well inside the 200 ms target, and the same before and after the change below.

Concurrent callers (p95 in ms; throughput in req/s). Default journal: 2 runs. WAL: 3 runs.

| Callers | SQLite default journal | SQLite WAL (shipped) |
|---|---|---|
| 4 | p95 101–167 · 78–112 req/s | p95 34–52 · 116–145 req/s |
| 8 | p95 **212–278** · 79–97 req/s | p95 **80–84** · 159–168 req/s |
| 8 (p99) | 1,062–1,525 | 206–587 |

With the default journal, adding callers made throughput *fall* (130 req/s at one caller, 78–112 at four, 79–97 at eight) and p95 at 8
callers broke the 200 ms target. That shape means contention, not slow compute. The audit write
opens a connection and commits per request, and the default rollback journal creates, syncs and
deletes a file on every commit, which serialises concurrent request threads. Switching the audit
log to write-ahead logging removed most of it. `synchronous` stays at its default (FULL): an audit
log must not trade durability for speed. `tests/test_audit_log.py` pins both settings.

## What this does not show

- **One worker, one machine.** The client competes with the server for CPU, so concurrency levels
  above 1 mostly measure queueing in a single process. A multi-worker or multi-replica deployment
  needs shared state first: per-account velocity history is in process memory, and SQLite is a
  single-writer store (the architecture doc names Redis and Postgres as the production path).
- **The p99 tail is still noisy** (206–587 ms across the WAL runs at 8 callers). Three runs give a
  range, not a confidence interval.
- **Warm process, synthetic traffic.** Cold start (model load) is excluded; real traffic has
  different account and amount distributions.
- **Client-side time.** It includes serialisation and the loopback hop, so it overstates the
  server's own handler time slightly.

So: the sub-200 ms requirement holds at p95 up to 8 concurrent callers on this machine, and it did
not before the WAL change. That is a statement about this code on this hardware, not a capacity claim.
