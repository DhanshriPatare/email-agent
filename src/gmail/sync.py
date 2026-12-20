"""Read your Gmail, label it, save reply drafts, add tentative events - safely.

    python -m src.gmail.sync --check          # sign in and show which account is connected
    python -m src.gmail.sync                  # PREVIEW (default): shows what it WOULD do, writes nothing
    python -m src.gmail.sync --apply          # really do it

Safety rules:
  * preview is the default; writing needs --apply
  * reply drafts are created, never sent (there is no send call anywhere)
  * events go on a separate 'Email Agent' calendar and are marked tentative
  * only plain 'create' actions with no review flags run automatically; updates, cancellations and anything
    uncertain stay in the queue and the email gets the Agent/Review label
  * running it twice does nothing new (an email is processed once; events have stable ids)
"""
from __future__ import annotations

import argparse
import sqlite3
from pathlib import Path

import joblib

from src.approval.db import connect, get
from src.approval.executor import approve, execute
from src.approval.ingest import analyse_email
from src.approval.llm_clients import from_spec
from src.approval.policy import load_policy
from src.approval.proposals import build_candidates, insert_proposal, payload_of

LABELS = {"meeting": "Meeting", "deadline_form": "Deadline", "reply_needed": "Reply", "fyi": "FYI", "review": "Review"}
TABLE = "CREATE TABLE IF NOT EXISTS synced_emails (email_id TEXT PRIMARY KEY, processed_at TEXT NOT NULL)"


def sync_decide(cfg: dict, kind: str, action: str, confidence, flags) -> str:
    """'auto' = do it now (safe and reversible); 'ask' = leave it in the queue."""
    if action != "create" or flags:
        return "ask"
    if kind == "reply_draft":
        return "auto" if cfg["drafts"] == "auto" else "ask"
    if kind in ("calendar_event", "task"):
        return "auto" if cfg["events"] == "auto" and (confidence or 0) >= cfg["min_confidence"] else "ask"
    return "ask"


def describe(kind, action, payload) -> str:
    if kind == "reply_draft":
        return f"{action} reply draft to {payload.get('to')}"
    when = payload.get("date") or payload.get("due_date") or "?"
    at = payload.get("time") or payload.get("due_time") or ""
    return f"{action} {kind}: {payload.get('title')!r} on {when} {at}".strip()


def sync(conn, gmail, backend, bundle, policy, *, writer=None, call_llm=None, limit=None) -> dict:
    cfg, writer = policy["sync"], writer or gmail
    conn.execute(TABLE)
    names = {k: f"{cfg['label_prefix']}/{v}" for k, v in LABELS.items()}
    label_ids = writer.ensure_labels(list(names.values()))
    llm = call_llm if cfg["drafts"] != "off" else None
    report = {"read": 0, "skipped": 0, "labeled": 0, "auto": 0, "queued": 0, "failed": 0, "plan": []}

    for mid in gmail.list_ids(cfg["query"], limit or cfg["max_emails"]):
        if conn.execute("SELECT 1 FROM synced_emails WHERE email_id=?", (mid,)).fetchone():
            report["skipped"] += 1
            continue
        email = gmail.get_email(mid)
        report["read"] += 1
        labels, probs, fields, draft = analyse_email(email, bundle, llm)
        wanted, queued = [l for l in labels], False
        lines = []
        for cand in build_candidates(email, labels, probs, fields, draft):
            pid = insert_proposal(conn, email, cand)
            if pid is None:
                continue
            row = get(conn, pid)
            if sync_decide(cfg, row["kind"], row["action"], row["confidence"], cand["flags"]) == "auto":
                approve(conn, pid, auto=True)
                try:
                    execute(conn, pid, backend)
                    report["auto"] += 1
                    lines.append("    " + describe(row["kind"], row["action"], payload_of(row)))
                except Exception as e:                       # noqa: BLE001 - e.g. a Google error; stays in the queue
                    report["failed"] += 1
                    queued = True
                    lines.append(f"    FAILED {row['kind']}: {e}")
            else:
                queued = True
                report["queued"] += 1
                lines.append("    waiting for you: " + describe(row["kind"], row["action"], payload_of(row)))
        if queued or fields["needs_review"]:
            wanted.append("review")
        wanted = list(dict.fromkeys(wanted))
        if wanted:
            writer.add_labels(mid, [label_ids[names[w]] for w in wanted])
            report["labeled"] += 1
        with conn:
            conn.execute("INSERT INTO synced_emails(email_id, processed_at) VALUES (?, datetime('now'))", (mid,))
        report["plan"].append(f"{(email.get('subject') or '(no subject)')[:60]!r}  ->  labels {[names[w] for w in wanted]}")
        report["plan"] += lines
    return report


def preview_connection(db_path: str):
    """A throw-away copy of your database, so a preview knows what was already done but changes nothing."""
    mem = connect(":memory:")
    if Path(db_path).exists():
        sqlite3.connect(db_path).backup(mem)
    return mem


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true", help="really write labels, drafts and events")
    ap.add_argument("--check", action="store_true", help="only sign in and show the connected account")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--config", default="config/policies.yaml")
    ap.add_argument("--db", default="data/agent.db")
    ap.add_argument("--bundle", default="models/bundle.joblib")
    ap.add_argument("--llm", help="ollama:<model> or anthropic[:<model>] for reply drafts")
    ap.add_argument("--client-secret", default="secrets/credentials.json")
    ap.add_argument("--token", default="secrets/token.json")
    a = ap.parse_args(argv)

    from src.gmail.auth import build_services, get_credentials
    from src.gmail.backend import GoogleBackend, Recorder
    from src.gmail.calendar_api import GoogleCalendarApi
    from src.gmail.gmail_api import GmailApi

    policy = load_policy(a.config)
    gmail_svc, cal_svc = build_services(get_credentials(a.client_secret, a.token))
    gmail = GmailApi(gmail_svc)
    if a.check:
        print(f"Signed in as {gmail.profile()}. Calendar scope is authorised too.")
        return
    cfg = policy["sync"]
    if a.apply:
        conn = connect(a.db)
        backend = GoogleBackend(gmail, GoogleCalendarApi(cal_svc, cfg["calendar_name"], cfg["timezone"]))
        writer = gmail
    else:
        conn, backend = preview_connection(a.db), Recorder()
        writer = backend
        print("PREVIEW - nothing will be written. Add --apply to do it for real.\n")
    report = sync(conn, gmail, backend, joblib.load(a.bundle), policy, writer=writer,
                  call_llm=from_spec(a.llm), limit=a.limit)
    print("\n".join(report["plan"]) or "(nothing new)")
    print(f"\nread {report['read']}, already done {report['skipped']}, labelled {report['labeled']}, "
          f"{'ran' if a.apply else 'would run'} {report['auto']} automatically, "
          f"{report['queued']} waiting for you, {report['failed']} failed")


if __name__ == "__main__":
    main()
