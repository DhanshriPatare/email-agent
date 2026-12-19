import csv
from datetime import datetime

import pandas as pd

from src.approval.backends import FakeCalendar, FileBackend
from src.approval.cli import run, stats
from src.approval.db import connect, get
from src.approval.ingest import process_email
from src.approval.policy import DEFAULT_POLICY
from src.classifier.bundle import fit_bundle, predict
from src.common.schema import COLUMNS
from src.data.make_synthetic import generate
from tests.helpers import make


def synthetic_csv(tmp_path, seed=1, n=120):
    path = tmp_path / "emails.csv"
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(generate(n, seed, 0.3))
    return str(path)


def fresh_emails(path, n=40):
    rows = pd.read_csv(path, dtype=str).fillna("").head(n).to_dict("records")
    for r in rows:
        r["timestamp"] = datetime.now().isoformat()                # so resolved dates are near today
    return rows


def test_bundle_predicts_known_templates(tmp_path):
    bundle = fit_bundle([synthetic_csv(tmp_path)], str(tmp_path / "b.joblib"))
    labels, probs = predict(bundle, "Review . Can we meet on Friday at 4 pm to discuss the review?")
    assert "meeting" in labels and set(probs) == {"meeting", "deadline_form", "reply_needed", "fyi"}


def test_ingest_creates_proposals_and_is_idempotent(tmp_path):
    path = synthetic_csv(tmp_path)
    bundle, conn = fit_bundle([path], str(tmp_path / "b.joblib")), connect()
    emails = fresh_emails(path)
    first = sum(len(process_email(conn, e, bundle, policy=DEFAULT_POLICY)) for e in emails)
    snapshot = conn.execute("SELECT id, status, action FROM proposals ORDER BY id").fetchall()
    again = sum(len(process_email(conn, e, bundle, policy=DEFAULT_POLICY)) for e in emails)
    assert first > 0 and again == 0
    assert conn.execute("SELECT id, status, action FROM proposals ORDER BY id").fetchall() == snapshot   # nothing changed


def test_auto_policy_only_ever_auto_runs_plain_creates(tmp_path):
    path = synthetic_csv(tmp_path)
    bundle, conn, cal = fit_bundle([path], str(tmp_path / "b.joblib")), connect(), FakeCalendar()
    auto = {"policies": {"calendar_event": {"autonomy": "auto", "min_confidence": 0.5},
                         "task": {"autonomy": "auto", "min_confidence": 0.5}},
            "earned_autonomy": DEFAULT_POLICY["earned_autonomy"]}
    for e in fresh_emails(path):
        process_email(conn, e, bundle, policy=auto, backend=cal)
    assert conn.execute("SELECT COUNT(*) FROM proposals WHERE auto=1 AND status='executed'").fetchone()[0] > 0
    assert conn.execute("SELECT COUNT(*) FROM proposals WHERE auto=1 AND action!='create'").fetchone()[0] == 0
    assert conn.execute("SELECT COUNT(*) FROM proposals WHERE kind='reply_draft' AND auto=1").fetchone()[0] == 0


def scripted(answers):
    it = iter(answers)
    return lambda prompt: next(it)


def test_cli_approve_edit_reject(tmp_path):
    conn = connect()
    [p1] = make(conn, 1, "Meet Thursday at 4 pm", thread="a")
    [p2] = make(conn, 2, "Meet Friday at 5 pm", thread="b")
    [p3] = make(conn, 3, "Let's meet Monday at 9 am", thread="c")
    lines = []
    run(conn, FileBackend(tmp_path), input_fn=scripted(["e", "title=Project review", "", "a", "r", "s"]), say=lines.append)
    assert get(conn, p1)["status"] == "executed" and get(conn, p1)["edited"] == 1
    assert get(conn, p2)["status"] == "rejected" and get(conn, p3)["status"] == "proposed"
    assert "SUMMARY:Project review" in (list((tmp_path / "calendar").glob("*.ics"))[0]).read_text()
    assert any("proposals waiting" in x for x in lines)


def test_cli_shows_a_failure_instead_of_crashing(tmp_path):
    conn = connect()
    [pid] = make(conn, 1, "Let's meet soon")                        # no date
    lines = []
    run(conn, FileBackend(tmp_path), input_fn=scripted(["a"]), say=lines.append)
    assert get(conn, pid)["status"] == "failed" and any("could not run" in x for x in lines)


def test_stats_prints(capsys):
    conn = connect()
    make(conn, 1, "Meet Thursday at 4 pm")
    stats(conn, DEFAULT_POLICY)
    assert "proposed" in capsys.readouterr().out
