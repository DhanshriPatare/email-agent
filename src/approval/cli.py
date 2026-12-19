"""Approve, edit or reject what the agent proposes - in the terminal.

    python -m src.approval.cli --db data/agent.db --out out        # review the queue
    python -m src.approval.cli --db data/agent.db --stats          # counts + earned-autonomy hints

Approved items are written to <out>/calendar/*.ics (import into Google Calendar) and <out>/drafts/*.txt.
"""
from __future__ import annotations

import argparse
import json

from src.approval.backends import FileBackend
from src.approval.db import connect
from src.approval.executor import approve, execute, reject
from src.approval.policy import earned_autonomy, load_policy


def show(row, edits, say) -> None:
    payload = {**json.loads(row["payload"]), **edits}
    say("-" * 70)
    say(f"#{row['id']}  {row['kind']} / {row['action']}   confidence {row['confidence']:.2f}   status {row['status']}")
    for flag in json.loads(row["flags"]):
        say(f"  ! {flag}")
    for k, v in payload.items():
        if k != "uid":
            say(f"  {k}: {v}")


def run(conn, backend, input_fn=input, say=print) -> None:
    rows = conn.execute("SELECT * FROM proposals WHERE status IN ('proposed','failed') ORDER BY id").fetchall()
    say(f"{len(rows)} proposals waiting.")
    for row in rows:
        edits: dict = {}
        while True:
            show(row, edits, say)
            ans = input_fn("a=approve  e=edit  r=reject  s=skip  q=quit > ").strip().lower()
            if ans == "q":
                return
            if ans == "s":
                break
            if ans == "r":
                reject(conn, row["id"], "rejected in cli")
                say("rejected.")
                break
            if ans == "e":
                while True:
                    line = input_fn("field=value (blank when done) > ").strip()
                    if not line:
                        break
                    key, _, value = line.partition("=")
                    edits[key.strip()] = None if value.strip().lower() in ("", "null", "none") else value.strip()
                continue
            if ans == "a":
                approve(conn, row["id"], edited=edits or None)
                try:
                    say(f"done: {execute(conn, row['id'], backend)}")
                except Exception as e:                   # noqa: BLE001
                    say(f"could not run it: {e}\n  Run the cli again, edit the fields and approve.")
                break
            say("Use a, e, r, s or q.")


def stats(conn, policy, say=print) -> None:
    for status, kind, n in conn.execute("SELECT status, kind, COUNT(*) FROM proposals GROUP BY status, kind"):
        say(f"  {status:<10}{kind:<16}{n}")
    for kind in ("calendar_event", "task"):
        e = earned_autonomy(conn, kind, policy)
        hint = "-> consider switching to 'auto' in config/policies.yaml" if e["suggest_promote"] else ""
        say(f"  {kind}: {e['approved_unchanged']}/{e['decisions']} approved unchanged, cautious rate {e['lower_bound']} {hint}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="data/agent.db")
    ap.add_argument("--out", default="out")
    ap.add_argument("--policy", default="config/policies.yaml")
    ap.add_argument("--stats", action="store_true")
    a = ap.parse_args()
    connection = connect(a.db)
    stats(connection, load_policy(a.policy)) if a.stats else run(connection, FileBackend(a.out))
