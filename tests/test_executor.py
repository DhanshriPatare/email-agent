from datetime import date, timedelta

import pytest

from src.approval.backends import FakeCalendar
from src.approval.db import connect, get
from src.approval.executor import approve, execute, recover_stuck, reject, validate_payload
from src.approval.proposals import payload_of
from tests.helpers import make


def test_approve_then_execute_runs_the_action_once():
    conn, cal = connect(), FakeCalendar()
    [pid] = make(conn, 1, "Meet Thursday at 4 pm")
    approve(conn, pid)
    first = execute(conn, pid, cal)
    assert execute(conn, pid, cal) == first                      # second call is a no-op
    assert cal.calls == 1 and len(cal.items) == 1 and get(conn, pid)["status"] == "executed"


def test_cannot_execute_without_approval():
    conn = connect()
    [pid] = make(conn, 1, "Meet Thursday at 4 pm")
    with pytest.raises(ValueError):
        execute(conn, pid, FakeCalendar())


def test_missing_date_fails_then_works_after_an_edit():
    conn, cal = connect(), FakeCalendar()
    [pid] = make(conn, 1, "Let's meet soon about the project")
    approve(conn, pid)
    with pytest.raises(ValueError):
        execute(conn, pid, cal)
    assert get(conn, pid)["status"] == "failed" and cal.calls == 0
    approve(conn, pid, edited={"date": (date.today() + timedelta(days=3)).isoformat()})
    execute(conn, pid, cal)
    assert get(conn, pid)["status"] == "executed" and get(conn, pid)["edited"] == 1


def test_crash_between_doing_it_and_recording_it_is_safe():
    conn, cal = connect(), FakeCalendar()
    [pid] = make(conn, 1, "Meet Thursday at 4 pm")
    approve(conn, pid)
    row = get(conn, pid)
    cal.apply(row["kind"], row["action"], payload_of(row))         # the action happened...
    conn.execute("UPDATE proposals SET status='executing' WHERE id=?", (pid,))   # ...then the process died
    conn.commit()
    assert recover_stuck(conn) == 1
    execute(conn, pid, cal)
    assert len(cal.items) == 1 and get(conn, pid)["status"] == "executed"


def test_backend_failure_is_recorded_and_can_be_retried():
    class Flaky:
        n = 0
        def apply(self, kind, action, payload):
            Flaky.n += 1
            if Flaky.n == 1:
                raise RuntimeError("calendar down")
            return {"ok": True}
    conn = connect()
    [pid] = make(conn, 1, "Meet Thursday at 4 pm")
    approve(conn, pid)
    with pytest.raises(RuntimeError):
        execute(conn, pid, Flaky())
    assert get(conn, pid)["status"] == "failed"
    approve(conn, pid)
    assert execute(conn, pid, Flaky()) == {"ok": True}


def test_reject_and_state_rules():
    conn = connect()
    [pid] = make(conn, 1, "Meet Thursday at 4 pm")
    reject(conn, pid, "not relevant")
    assert get(conn, pid)["status"] == "rejected"
    with pytest.raises(ValueError):
        approve(conn, pid)


def test_validation_rules():
    good = {"uid": "u@x", "title": "Review", "date": (date.today() + timedelta(days=2)).isoformat(), "time": "16:00"}
    validate_payload("calendar_event", "create", good)
    for bad in ({"title": ""}, {"title": "x\x00y"}, {"date": "2020-01-01"}, {"date": "tomorrow"},
                {"time": "4pm"}, {"link": "javascript:alert(1)"}, {"uid": ""}):
        with pytest.raises(ValueError):
            validate_payload("calendar_event", "create", {**good, **bad})
