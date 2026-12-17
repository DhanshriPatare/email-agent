import mailbox
from email.message import EmailMessage

import numpy as np

from src.data.from_mbox import convert
from src.data.label_tool import parse_choice
from src.eval.metrics import bootstrap_macro_f1_ci, macro_f1, per_label_prf


def test_parse_choice():
    assert parse_choice("m") == ["meeting"]
    assert parse_choice("rd") == ["deadline_form", "reply_needed"]   # canonical order
    assert parse_choice("mx") is None and parse_choice("") is None


def _mbox(tmp_path):
    path = tmp_path / "t.mbox"
    box = mailbox.mbox(str(path))
    def add(frm, subj, body, date, thr):
        m = EmailMessage()
        m["From"], m["Subject"], m["Date"], m["X-GM-THRID"] = frm, subj, date, thr
        m.set_content(body)
        box.add(m)
    add("a@x.com", "Meeting", "Call me on +91 98765 43210 or mail b@y.com\n> old quoted text", "Mon, 06 Jan 2025 10:00:00 +0000", "1")
    add("boss@company.com", "Secret", "internal", "Tue, 07 Jan 2025 10:00:00 +0000", "2")
    add("c@x.com", "Old", "too old", "Mon, 01 Jan 2024 10:00:00 +0000", "3")
    box.flush()
    return str(path)


def test_convert_filters_redacts_and_drops_quotes(tmp_path):
    rows = convert(_mbox(tmp_path), after="2025-01-01", exclude=["@company.com"], redact=True)
    assert len(rows) == 1
    body = rows[0]["body"]
    assert "<PHONE>" in body and "<EMAIL>" in body and "old quoted" not in body
    assert rows[0]["thread_id"] == "t_1" and rows[0]["labels"] == ""


def test_bootstrap_ci_brackets_point_estimate():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, size=(200, 4))
    pred = np.where(rng.random(y.shape) < 0.85, y, 1 - y)
    groups = np.repeat(np.arange(100), 2)
    lo, hi = bootstrap_macro_f1_ci(y, pred, groups, n_boot=300)
    point = macro_f1(per_label_prf(y, pred))
    assert lo <= point <= hi and hi - lo > 0


def test_labeled_mboxes_merge_by_message_id(tmp_path):
    from src.data.from_labeled_mboxes import collect

    def make(name, msgs):
        path = tmp_path / name
        box = mailbox.mbox(str(path))
        for mid, subj in msgs:
            m = EmailMessage()
            m["From"], m["Subject"], m["Message-ID"] = "a@x.com", subj, mid
            m["Date"] = "Mon, 06 Jan 2025 10:00:00 +0000"
            m.set_content("body text " + subj)
            box.add(m)
        box.flush()
        return str(path)

    meeting = make("m.mbox", [("<1@x>", "Call"), ("<2@x>", "Sync")])
    form = make("d.mbox", [("<2@x>", "Sync"), ("<3@x>", "Form")])
    rows = collect([("meeting", meeting), ("deadline_form", form)])
    by_subject = {r["subject"]: r["labels"] for r in rows}
    assert len(rows) == 3
    assert by_subject["Sync"] == "meeting|deadline_form"
    assert by_subject["Call"] == "meeting" and by_subject["Form"] == "deadline_form"
