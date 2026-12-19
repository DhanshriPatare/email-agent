"""Approve, reject and EXECUTE proposals so that an action happens at most once.

Guarantee: calling execute() twice, or retrying after a crash, never creates a duplicate.
  1. the proposal is claimed with an atomic status change (approved -> executing)
  2. the 'executions' table (primary key = idempotency key) remembers what already happened
  3. backends are idempotent by uid, so a crash between 'did it' and 'wrote it down' is harmless:
     recover_stuck() puts such proposals back to 'approved' and the retry rewrites the same item
"""
from __future__ import annotations

import json
import re
from datetime import date, datetime, timedelta

from src.approval.db import get, log, now


def validate_payload(kind: str, action: str, p: dict) -> None:
    """Raises ValueError with a plain-English reason. Runs on the FINAL (possibly edited) payload."""
    if not p.get("uid"):
        raise ValueError("missing uid")

    def text(field, limit):
        v = p.get(field)
        if not isinstance(v, str) or not v.strip() or len(v) > limit or re.search(r"[\x00-\x08\x0b-\x1f]", v):
            raise ValueError(f"'{field}' must be 1-{limit} characters of plain text")

    def plausible(field):
        try:
            d = date.fromisoformat(str(p.get(field)))
        except ValueError:
            raise ValueError(f"'{field}' needs a real date as YYYY-MM-DD") from None
        today = date.today()
        if not today - timedelta(days=30) <= d <= today + timedelta(days=800):
            raise ValueError(f"'{field}' ({d}) is too far from today")

    def optional_time(field):
        if p.get(field) and not re.fullmatch(r"([01]\d|2[0-3]):[0-5]\d", str(p[field])):
            raise ValueError(f"'{field}' must be HH:MM")

    def optional_link():
        if p.get("link") and not re.fullmatch(r"https?://\S+", str(p["link"])):
            raise ValueError("'link' must start with http:// or https://")

    if kind == "calendar_event":
        text("title", 200); plausible("date"); optional_time("time"); optional_link()
    elif kind == "task":
        text("title", 200); plausible("due_date"); optional_time("due_time"); optional_link()
    elif kind == "reply_draft":
        text("to", 320); text("subject", 300); text("draft", 3000)
    else:
        raise ValueError(f"unknown kind {kind}")


def approve(conn, pid: int, edited: dict | None = None, auto: bool = False) -> None:
    row = get(conn, pid)
    if row is None:
        raise KeyError(pid)
    if row["status"] not in ("proposed", "failed"):
        raise ValueError(f"cannot approve a proposal that is {row['status']}")
    payload = json.loads(row["payload"])
    if edited:
        payload.update(edited)
    with conn:
        conn.execute("UPDATE proposals SET payload=?, status='approved', decided_at=?, edited=?, auto=? WHERE id=?",
                     (json.dumps(payload), now(), 1 if edited else row["edited"], 1 if auto else 0, pid))
        log(conn, pid, "approved", "auto" if auto else ("edited" if edited else "as proposed"))


def reject(conn, pid: int, reason: str = "") -> None:
    row = get(conn, pid)
    if row is None or row["status"] not in ("proposed", "failed"):
        raise ValueError("only waiting proposals can be rejected")
    with conn:
        conn.execute("UPDATE proposals SET status='rejected', decided_at=? WHERE id=?", (now(), pid))
        log(conn, pid, "rejected", reason)


def _fail(conn, pid, why) -> None:
    with conn:
        conn.execute("UPDATE proposals SET status='failed' WHERE id=?", (pid,))
        log(conn, pid, "failed", why)


def execute(conn, pid: int, backend) -> dict:
    row = get(conn, pid)
    if row is None:
        raise KeyError(pid)
    done = conn.execute("SELECT result FROM executions WHERE idem_key=?", (row["idem_key"],)).fetchone()
    if row["status"] == "executed" and done:
        return json.loads(done["result"])
    if row["status"] != "approved":
        raise ValueError(f"cannot execute a proposal that is {row['status']}")
    payload = json.loads(row["payload"])
    try:
        validate_payload(row["kind"], row["action"], payload)
    except ValueError as e:
        _fail(conn, pid, e)
        raise
    with conn:                                           # claim it: only one caller can win this update
        claimed = conn.execute("UPDATE proposals SET status='executing' WHERE id=? AND status='approved'", (pid,))
        if claimed.rowcount != 1:
            raise ValueError("already being executed")
    if done:
        result = json.loads(done["result"])              # it already happened before a crash
    else:
        try:
            result = backend.apply(row["kind"], row["action"], payload)
        except Exception as e:                           # noqa: BLE001 - any backend failure is recorded
            _fail(conn, pid, e)
            raise
        with conn:
            conn.execute("INSERT OR IGNORE INTO executions(idem_key, result, at) VALUES (?,?,?)",
                         (row["idem_key"], json.dumps(result), now()))
    with conn:
        conn.execute("UPDATE proposals SET status='executed' WHERE id=?", (pid,))
        log(conn, pid, "executed", json.dumps(result)[:200])
    return result


def recover_stuck(conn) -> int:
    """After a crash: anything left 'executing' goes back to 'approved' so it can be retried safely."""
    with conn:
        n = conn.execute("UPDATE proposals SET status='approved' WHERE status='executing'").rowcount
    return n
