"""The audit log is the compliance artifact; these pin the two properties that matter."""

import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cerberus.serving.audit import AuditLog


def _record(log: AuditLog, txn: str) -> None:
    log.record(
        transaction_id=txn,
        account_id="acct_1",
        segment="grocery_essentials",
        amount=120.0,
        risk_score=0.42,
        decision="review",
        ring_id=None,
        ring_check="ok",
        model_version="baseline",
        reason_codes=["high_transaction_velocity"],
    )


def test_audit_log_uses_wal_and_keeps_full_durability(tmp_path):
    """WAL removed the per-commit journal churn that serialised concurrent requests (p95 at
    8 callers fell from 212-278 ms to 80-84 ms, see docs/PERFORMANCE.md). `synchronous` must
    stay FULL (2): faster by weakening durability would defeat an audit log's purpose."""
    db = tmp_path / "audit.db"
    AuditLog(db)
    conn = sqlite3.connect(db)
    try:
        assert conn.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal"
    finally:
        conn.close()

    # a fresh connection (as every request opens) reports the library default, not NORMAL/OFF
    conn = sqlite3.connect(db)
    try:
        assert conn.execute("PRAGMA synchronous").fetchone()[0] == 2
    finally:
        conn.close()


def test_audit_log_is_append_only_in_order(tmp_path):
    log = AuditLog(tmp_path / "audit.db")
    for i in range(3):
        _record(log, f"txn_{i}")
    recent = log.recent(limit=10)
    assert [r["transaction_id"] for r in recent] == ["txn_2", "txn_1", "txn_0"]
    assert log.get("txn_1")["decision"] == "review"
    assert log.get("missing") is None
