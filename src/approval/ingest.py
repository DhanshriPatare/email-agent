"""Run emails through classify -> extract -> propose (-> auto-run if the policy allows).

    python -m src.approval.ingest --emails data/synthetic/emails.csv --limit 30
    python -m src.approval.ingest --emails data/real/emails_raw.csv --bundle models/bundle.joblib --llm ollama:llama3.2

Running it twice on the same emails adds nothing new (idempotent).
"""
from __future__ import annotations

import argparse
from datetime import datetime

import joblib
import pandas as pd

from src.approval.backends import FileBackend
from src.approval.db import connect, get
from src.approval.drafts import make_reply_draft
from src.approval.executor import approve, execute
from src.approval.llm_clients import from_spec
from src.approval.policy import decide, load_policy
from src.approval.proposals import build_candidates, insert_proposal
from src.classifier.bundle import predict
from src.extract.pipeline import extract_fields


def _received(email: dict) -> datetime:
    try:
        return datetime.fromisoformat(str(email.get("timestamp")))
    except ValueError:
        return datetime.now()


def analyse_email(email: dict, bundle: dict, call_llm=None):
    """classify + extract (+ draft a reply). Returns (labels, probs, fields, draft)."""
    subject, body = str(email.get("subject") or ""), str(email.get("body") or "")
    labels, probs = predict(bundle, f"{subject} . {body}")
    fields = extract_fields(subject, body, _received(email), labels)
    draft = make_reply_draft(subject, body, call_llm) if (call_llm and "reply_needed" in labels) else None
    return labels, probs, fields, draft


def process_email(conn, email: dict, bundle: dict, *, call_llm=None, policy=None, backend=None) -> list[int]:
    policy = policy or load_policy()
    labels, probs, fields, draft = analyse_email(email, bundle, call_llm)
    created = []
    for cand in build_candidates(email, labels, probs, fields, draft):
        pid = insert_proposal(conn, email, cand)
        if pid is None:
            continue
        created.append(pid)
        row = get(conn, pid)
        if backend and decide(policy, row["kind"], row["confidence"], cand["flags"], row["action"]) == "auto":
            approve(conn, pid, auto=True)
            try:
                execute(conn, pid, backend)
            except Exception:                            # noqa: BLE001 - recorded as 'failed' in the audit log
                pass
    return created


def main(emails_path, db_path, bundle_path, policy_path, limit, llm_spec, auto_out, received_now=False):
    conn, bundle, policy = connect(db_path), joblib.load(bundle_path), load_policy(policy_path)
    df = pd.read_csv(emails_path, dtype=str).fillna("")
    df = df.sort_values("timestamp", kind="stable")        # oldest first, so a later email can update an earlier one
    if limit:
        df = df.head(limit)
    if received_now:                                     # DEMO ONLY: pretend every email just arrived
        df["timestamp"] = datetime.now().isoformat()
    call_llm, backend = from_spec(llm_spec), (FileBackend(auto_out) if auto_out else None)
    total = sum(len(process_email(conn, r, bundle, call_llm=call_llm, policy=policy, backend=backend))
                for r in df.to_dict("records"))
    print(f"processed {len(df)} emails -> {total} new proposals")
    for status, n in conn.execute("SELECT status, COUNT(*) FROM proposals GROUP BY status"):
        print(f"  {status:<10}{n}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--emails", required=True)
    ap.add_argument("--db", default="data/agent.db")
    ap.add_argument("--bundle", default="models/bundle.joblib")
    ap.add_argument("--policy", default="config/policies.yaml")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--llm", help="ollama:<model> or anthropic[:<model>] for reply drafts")
    ap.add_argument("--received-now", action="store_true",
                    help="DEMO ONLY: treat all emails as received now (old emails would resolve to past dates)")
    ap.add_argument("--auto-out", help="folder; only needed if your policy allows 'auto' for some kind")
    a = ap.parse_args()
    main(a.emails, a.db, a.bundle, a.policy, a.limit, a.llm, a.auto_out, a.received_now)
