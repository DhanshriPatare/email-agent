"""Turn classifier + extractor output into proposals, and keep them consistent over a thread.

Rules that make it safe:
  * the same email can never create the same proposal twice (UNIQUE idempotency key)
  * the same event repeated in a later email is skipped (duplicate)
  * a changed date/time on an already-executed event becomes an UPDATE of the same event, not a new one
  * 'cancelled' in a later email becomes a CANCEL of that event
"""
from __future__ import annotations

import hashlib
import json
import re

from src.approval.db import get, log, now

CORE = {"calendar_event": ("title", "date", "time"), "task": ("title", "due_date", "due_time"), "reply_draft": ()}
CANCEL_RE = re.compile(r"\b(cancell?ed|postponed|called off|no longer (?:going|happening|needed))\b", re.I)
ACTIVE = ("proposed", "approved", "executing", "executed")


def uid_for(identity: str) -> str:
    """Stable id of a real-world item: the same thread and kind always map to the same event."""
    return hashlib.sha256(identity.encode()).hexdigest()[:32] + "@email-agent"


def core(kind: str, payload: dict) -> dict:
    return {k: payload.get(k) for k in CORE[kind]}


def idem_key(email_id, kind, action, payload) -> str:
    basis = payload if kind == "reply_draft" else core(kind, payload)
    return hashlib.sha256(json.dumps([email_id, kind, action, basis], sort_keys=True).encode()).hexdigest()


def build_candidates(email: dict, labels, probs: dict, fields: dict, draft: str | None = None) -> list[dict]:
    when, links, flags = fields["when"], fields["links"], list(fields["review_reasons"])
    title = (email.get("subject") or "(no subject)").strip()[:200]
    cancelled = bool(CANCEL_RE.search(f"{email.get('subject', '')} {email.get('body', '')}"))
    out = []
    if "meeting" in labels and not cancelled:             # a 'cancelled' email must not create a new event
        out.append({"kind": "calendar_event", "confidence": probs["meeting"], "flags": flags,
                    "payload": {"title": title, "date": when["date"], "time": when["time"],
                                "link": (links["meeting"] or [None])[0], "thread_id": email.get("thread_id")}})
    if "deadline_form" in labels:
        out.append({"kind": "task", "confidence": probs["deadline_form"], "flags": flags,
                    "payload": {"title": title, "due_date": when["date"], "due_time": when["time"],
                                "link": (links["form"] or links["other"] or [None])[0],
                                "thread_id": email.get("thread_id")}})
    if "reply_needed" in labels and draft:
        out.append({"kind": "reply_draft", "confidence": probs["reply_needed"], "flags": [],
                    "payload": {"to": email.get("sender", ""), "subject": "Re: " + title, "draft": draft,
                                "thread_id": email.get("thread_id"), "in_reply_to": email.get("message_id")}})
    if cancelled:
        out.append({"kind": "calendar_event", "action": "cancel", "confidence": 1.0, "flags": [], "payload": {}})
    return out


def _withdraw(conn, row, reason: str) -> None:
    """The SYSTEM takes back a proposal that is no longer relevant. Not a human decision, so not 'rejected'."""
    with conn:
        conn.execute("UPDATE proposals SET status='withdrawn', decided_at=? WHERE id=?", (now(), row["id"]))
        log(conn, row["id"], "withdrawn", reason)


def insert_proposal(conn, email: dict, cand: dict):
    """Returns the new proposal id, or None if it was a duplicate / not needed.

    The idempotency check comes FIRST and touches nothing: replaying an email that was already processed
    must leave the queue exactly as it was.
    """
    kind, requested = cand["kind"], cand.get("action", "create")
    identity = f"{email['thread_id']}:{kind}"
    payload = dict(cand["payload"])
    key = idem_key(email["email_id"], kind, requested, {} if requested == "cancel" else payload)
    if conn.execute("SELECT 1 FROM proposals WHERE idem_key=?", (key,)).fetchone():
        return None

    latest = conn.execute(f"SELECT * FROM proposals WHERE identity=? AND status IN {ACTIVE} ORDER BY id DESC LIMIT 1",
                          (identity,)).fetchone()
    executed = conn.execute("SELECT * FROM proposals WHERE identity=? AND status='executed' ORDER BY id DESC LIMIT 1",
                            (identity,)).fetchone()
    alive = executed is not None and executed["action"] != "cancel"          # a real item exists out there
    waiting = latest is not None and latest["status"] == "proposed"
    action = requested

    if requested == "cancel":
        if not alive and not waiting:
            return None                                       # nothing exists and nothing is pending
        if waiting:
            _withdraw(conn, latest, "cancelled by a later email")
        if not alive:
            return None                                       # it never happened, so there is nothing to cancel
        payload = json.loads(executed["payload"])             # cancel the item that really exists
    elif kind == "reply_draft":
        if latest is not None:                                # one draft per thread at a time
            return None
    else:
        new_core = core(kind, payload)
        if alive and core(kind, json.loads(executed["payload"])) == new_core:
            if waiting:                                       # a pending change that has been reverted
                _withdraw(conn, latest, "reverted by a newer email")
            return None                                       # same as what already exists
        if latest is not None and latest["action"] != "cancel" and core(kind, json.loads(latest["payload"])) == new_core:
            return None                                       # the same change is already pending / in progress
        if waiting:
            _withdraw(conn, latest, "superseded by a newer email")
        action = "update" if alive else "create"

    payload["uid"] = uid_for(identity)
    with conn:
        cur = conn.execute(
            "INSERT INTO proposals(idem_key, identity, email_id, thread_id, kind, action, payload, confidence, flags,"
            " status, created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (key, identity, email["email_id"], email["thread_id"], kind, action, json.dumps(payload),
             cand.get("confidence"), json.dumps(cand.get("flags", [])), "proposed", now()))
        log(conn, cur.lastrowid, "proposed", f"{kind}/{action}")
    return cur.lastrowid


def pending(conn) -> list:
    return conn.execute("SELECT * FROM proposals WHERE status='proposed' ORDER BY id").fetchall()


def payload_of(row) -> dict:
    return json.loads(row["payload"])


__all__ = ["build_candidates", "insert_proposal", "pending", "payload_of", "uid_for", "get"]
