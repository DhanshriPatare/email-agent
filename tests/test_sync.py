import csv
from datetime import datetime

import pandas as pd
import pytest

from src.approval.db import connect
from src.approval.policy import DEFAULT_POLICY, DEFAULT_SYNC, load_policy
from src.classifier.bundle import fit_bundle
from src.common.schema import COLUMNS
from src.data.make_synthetic import generate
from src.extract.pipeline import extract_fields
from src.gmail.backend import GoogleBackend, Recorder
from src.gmail.fakes import FakeGmail, FakeGoogleCalendar
from src.gmail.sync import preview_connection, sync, sync_decide

ALL = ("meeting", "deadline_form", "reply_needed", "fyi")
THREAD = "abcdef0123456789"


def pol(**sync_cfg):
    return {**DEFAULT_POLICY, "sync": {**DEFAULT_SYNC, **sync_cfg}}


def mk(i, subject, body, labels, thread=None):
    return {"email_id": f"m{i}", "thread_id": thread or f"abc{i:010x}", "timestamp": datetime.now().isoformat(),
            "sender": "ana@x.com", "subject": subject, "body": body, "message_id": f"<{i}@mail>", "_labels": labels}


@pytest.fixture(autouse=True)
def controlled_classifier(monkeypatch):
    """These tests are about the orchestration, so the classifier's answer is dictated by the email itself."""
    def fake(email, bundle, call_llm=None):
        labels = email["_labels"]
        probs = {l: (0.95 if l in labels else 0.05) for l in ALL}
        fields = extract_fields(email["subject"], email["body"], datetime.fromisoformat(email["timestamp"]), labels)
        return labels, probs, fields, (call_llm("x") if call_llm and "reply_needed" in labels else None)
    monkeypatch.setattr("src.gmail.sync.analyse_email", fake)


def rig(emails):
    gm, cal = FakeGmail(emails), FakeGoogleCalendar()
    return gm, cal, GoogleBackend(gm, cal), connect()


LLM = lambda prompt: "Thanks, will do."          # noqa: E731
BASIC = [mk(1, "Review", "Meet Thursday at 4 pm", ["meeting"]),
         mk(2, "Form", "Fill the form by Friday: https://forms.gle/abc", ["deadline_form"]),
         mk(3, "Question", "Can you confirm?", ["reply_needed"]),
         mk(4, "Digest", "Weekly highlights", ["fyi"])]


def test_labels_drafts_and_events_all_land():
    gm, cal, backend, conn = rig(BASIC)
    report = sync(conn, gm, backend, None, pol(), call_llm=LLM)
    assert gm.applied == {"m1": {"L_Agent/Meeting"}, "m2": {"L_Agent/Deadline"}, "m3": {"L_Agent/Reply"}, "m4": {"L_Agent/FYI"}}
    assert len(cal.events) == 2 and all(e["status"] == "tentative" for e in cal.events.values())
    assert len(gm.drafts) == 1 and gm.drafts[0]["to"] == "ana@x.com" and gm.drafts[0]["thread_id"] == BASIC[2]["thread_id"]
    assert (report["read"], report["auto"], report["queued"], report["failed"]) == (4, 3, 0, 0)


def test_running_it_again_does_nothing_new():
    gm, cal, backend, conn = rig(BASIC)
    sync(conn, gm, backend, None, pol(), call_llm=LLM)
    calls, events, drafts = gm.calls, dict(cal.events), list(gm.drafts)
    again = sync(conn, gm, backend, None, pol(), call_llm=LLM)
    assert again["read"] == 0 and again["skipped"] == 4
    assert gm.calls == calls and cal.events == events and gm.drafts == drafts


def test_preview_writes_nothing_anywhere(tmp_path):
    gm, cal, _, _ = rig(BASIC)
    rec, db_path = Recorder(), tmp_path / "none.db"
    report = sync(preview_connection(str(db_path)), gm, rec, None, pol(), writer=rec, call_llm=LLM)
    assert gm.calls == 0 and gm.drafts == [] and cal.events == {} and gm.labels == {}
    assert not db_path.exists()                                    # the real database was not even created
    assert report["auto"] == 3 and len(report["plan"]) >= 4
    assert ("label", "m1", ["Agent/Meeting"]) in rec.actions


def test_unclear_dates_are_queued_and_marked_for_review():
    emails = [mk(5, "Sync", "Let's meet soon about the project", ["meeting"])]
    gm, cal, backend, conn = rig(emails)
    report = sync(conn, gm, backend, None, pol(), call_llm=LLM)
    assert cal.events == {} and report["queued"] == 1
    assert gm.applied["m5"] == {"L_Agent/Meeting", "L_Agent/Review"}


def test_reschedule_and_cancel_are_never_automatic():
    emails = [mk(6, "Review", "Meet Thursday at 4 pm", ["meeting"], THREAD),
              mk(7, "Review", "Moved to Friday at 5 pm", ["meeting"], THREAD),
              mk(8, "Review", "Sorry, the meeting is cancelled", ["fyi"], THREAD)]
    gm, cal, backend, conn = rig(emails)
    report = sync(conn, gm, backend, None, pol(), call_llm=LLM)
    event = next(iter(cal.events.values()))
    assert len(cal.events) == 1 and event["time"] != "17:00" and event["status"] == "tentative"   # original untouched
    assert "L_Agent/Review" in gm.applied["m7"] and "L_Agent/Review" in gm.applied["m8"]
    assert report["auto"] == 1 and report["queued"] == 2


def test_settings_control_what_is_automatic():
    gm, cal, backend, conn = rig(BASIC)
    sync(conn, gm, backend, None, pol(events="ask"), call_llm=LLM)
    assert cal.events == {} and len(gm.drafts) == 1                     # drafts still auto

    gm, cal, backend, conn = rig(BASIC)
    sync(conn, gm, backend, None, pol(drafts="ask"), call_llm=LLM)
    assert gm.drafts == [] and len(cal.events) == 2

    gm, cal, backend, conn = rig(BASIC)
    asked = []
    sync(conn, gm, backend, None, pol(drafts="off"), call_llm=lambda p: asked.append(p) or "x")
    assert asked == [] and gm.drafts == []                              # the model is not even called

    gm, cal, backend, conn = rig(BASIC)
    sync(conn, gm, backend, None, pol(min_confidence=0.99), call_llm=LLM)
    assert cal.events == {}                                             # 0.95 < 0.99


def test_one_failure_does_not_stop_the_rest():
    class BrokenCalendar(FakeGoogleCalendar):
        def upsert(self, kind, payload):
            raise RuntimeError("calendar unavailable")
    gm, cal = FakeGmail(BASIC), BrokenCalendar()
    report = sync(connect(), gm, GoogleBackend(gm, cal), None, pol(), call_llm=LLM)
    assert report["failed"] == 2 and len(gm.drafts) == 1 and set(gm.applied) == {"m1", "m2", "m3", "m4"}
    assert "L_Agent/Review" in gm.applied["m1"]


def test_sync_decide_matrix():
    cfg = DEFAULT_SYNC
    assert sync_decide(cfg, "calendar_event", "create", 0.9, []) == "auto"
    assert sync_decide(cfg, "calendar_event", "create", 0.5, []) == "ask"
    assert sync_decide(cfg, "calendar_event", "create", 0.9, ["x"]) == "ask"
    assert sync_decide(cfg, "calendar_event", "update", 0.9, []) == "ask"
    assert sync_decide(cfg, "calendar_event", "cancel", 0.9, []) == "ask"
    assert sync_decide(cfg, "reply_draft", "create", 0.9, []) == "auto"
    assert sync_decide({**cfg, "drafts": "ask"}, "reply_draft", "create", 0.9, []) == "ask"


def test_sync_section_of_the_config(tmp_path):
    assert load_policy(None)["sync"]["drafts"] == "auto"
    f = tmp_path / "p.yaml"
    f.write_text("sync:\n  events: ask\n  calendar_name: Mine\n")
    cfg = load_policy(str(f))["sync"]
    assert cfg["events"] == "ask" and cfg["calendar_name"] == "Mine" and cfg["timezone"] == "Asia/Kolkata"
    f.write_text("sync:\n  drafts: always\n")
    with pytest.raises(ValueError):
        load_policy(str(f))


def test_the_shipped_config_file_is_valid():
    cfg = load_policy("config/policies.yaml")
    assert cfg["sync"]["label_prefix"] == "Agent" and cfg["sync"]["drafts"] in {"auto", "ask", "off"}


def test_with_a_real_trained_model_end_to_end(tmp_path, monkeypatch):
    monkeypatch.undo()                                                  # use the real analyse_email this time
    path = tmp_path / "emails.csv"
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(generate(120, 1, 0.3))
    bundle = fit_bundle([str(path)], str(tmp_path / "b.joblib"))
    rows = pd.read_csv(path, dtype=str).fillna("").head(30).to_dict("records")
    for r in rows:
        r["timestamp"], r["message_id"] = datetime.now().isoformat(), None
    gm, cal, backend, conn = rig(rows)
    first = sync(conn, gm, backend, bundle, pol(), call_llm=LLM)
    again = sync(conn, gm, backend, bundle, pol(), call_llm=LLM)
    assert first["read"] == 30 and first["labeled"] > 0 and again["read"] == 0
