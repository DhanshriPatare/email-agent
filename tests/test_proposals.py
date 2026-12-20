from src.approval.backends import FakeCalendar
from src.approval.db import connect, get
from src.approval.executor import approve, execute
from src.approval.proposals import payload_of
from tests.helpers import make


def test_same_email_twice_creates_one_proposal():
    conn = connect()
    assert len(make(conn, 1, "Meet Thursday at 4 pm")) == 1
    assert make(conn, 1, "Meet Thursday at 4 pm") == []


def test_same_event_in_a_later_email_is_a_duplicate():
    conn = connect()
    make(conn, 1, "Meet Thursday at 4 pm")
    assert make(conn, 2, "Reminder: Thursday at 4 pm") == []


def test_reschedule_after_execution_becomes_an_update_of_the_same_event():
    conn, cal = connect(), FakeCalendar()
    [first] = make(conn, 1, "Meet Thursday at 4 pm")
    approve(conn, first)
    execute(conn, first, cal)
    [second] = make(conn, 2, "Moved to Friday at 5 pm")
    assert get(conn, second)["action"] == "update"
    assert payload_of(get(conn, second))["uid"] == payload_of(get(conn, first))["uid"]


def test_reschedule_while_still_waiting_replaces_the_old_proposal():
    conn = connect()
    [first] = make(conn, 1, "Meet Thursday at 4 pm")
    [second] = make(conn, 2, "Moved to Friday at 5 pm")
    assert get(conn, first)["status"] == "withdrawn" and get(conn, second)["action"] == "create"


def test_cancel_after_execution_cancels_the_event():
    conn, cal = connect(), FakeCalendar()
    [first] = make(conn, 1, "Meet Thursday at 4 pm")
    approve(conn, first)
    execute(conn, first, cal)
    [cancel] = make(conn, 2, "Sorry, the meeting is cancelled")
    assert get(conn, cancel)["action"] == "cancel"
    approve(conn, cancel)
    execute(conn, cancel, cal)
    assert list(cal.items.values())[0]["status"] == "cancelled"


def test_cancel_before_anything_happened_just_withdraws():
    conn = connect()
    [first] = make(conn, 1, "Meet Thursday at 4 pm")
    assert make(conn, 2, "Sorry, the meeting is cancelled") == []
    assert get(conn, first)["status"] == "withdrawn"


def test_meeting_back_on_after_cancellation_creates_it_again():
    conn, cal = connect(), FakeCalendar()
    [first] = make(conn, 1, "Meet Thursday at 4 pm")
    approve(conn, first); execute(conn, first, cal)
    [cancel] = make(conn, 2, "The meeting is cancelled")
    approve(conn, cancel); execute(conn, cancel, cal)
    [again] = make(conn, 3, "Good news, we are back on: Thursday at 4 pm")
    assert get(conn, again)["action"] == "create"


def test_one_reply_draft_per_thread():
    conn = connect()
    assert len(make(conn, 1, "Can you confirm?", labels=("reply_needed",))) == 1
    assert make(conn, 2, "Please reply", labels=("reply_needed",)) == []


def test_fyi_creates_nothing():
    assert make(connect(), 1, "Highlights of the week", labels=("fyi",)) == []


def test_deadline_becomes_a_task_with_the_form_link():
    conn = connect()
    [pid] = make(conn, 1, "Fill the form by Friday: https://forms.gle/abc", labels=("deadline_form",))
    row = get(conn, pid)
    assert row["kind"] == "task" and payload_of(row)["link"] == "https://forms.gle/abc"


def test_replaying_old_emails_changes_nothing():
    """The bug this guards against: replaying email 1 used to withdraw the newer proposal from email 2."""
    conn = connect()
    make(conn, 1, "Meet Thursday at 4 pm")
    make(conn, 2, "Moved to Friday at 5 pm")
    before = conn.execute("SELECT id, status, action FROM proposals ORDER BY id").fetchall()
    assert make(conn, 1, "Meet Thursday at 4 pm") == [] and make(conn, 2, "Moved to Friday at 5 pm") == []
    assert conn.execute("SELECT id, status, action FROM proposals ORDER BY id").fetchall() == before


def test_a_second_reschedule_is_still_an_update_of_the_existing_event():
    conn, cal = connect(), FakeCalendar()
    [first] = make(conn, 1, "Meet Thursday at 4 pm")
    approve(conn, first); execute(conn, first, cal)
    [second] = make(conn, 2, "Moved to Friday at 5 pm")
    [third] = make(conn, 3, "Actually Monday at 9 am")
    assert get(conn, second)["status"] == "withdrawn" and get(conn, third)["action"] == "update"


def test_reverting_a_pending_change_leaves_the_existing_event_alone():
    conn, cal = connect(), FakeCalendar()
    [first] = make(conn, 1, "Meet Thursday at 4 pm")
    approve(conn, first); execute(conn, first, cal)
    [second] = make(conn, 2, "Moved to Friday at 5 pm")
    assert make(conn, 3, "Never mind, Thursday at 4 pm after all") == []
    assert get(conn, second)["status"] == "withdrawn"


def test_cancel_while_a_change_is_pending_cancels_the_real_event():
    conn, cal = connect(), FakeCalendar()
    [first] = make(conn, 1, "Meet Thursday at 4 pm")
    approve(conn, first); execute(conn, first, cal)
    [change] = make(conn, 2, "Moved to Friday at 5 pm")
    [cancel] = make(conn, 3, "Sorry, the meeting is cancelled")
    assert get(conn, change)["status"] == "withdrawn" and get(conn, cancel)["action"] == "cancel"
    approve(conn, cancel); execute(conn, cancel, cal)
    assert list(cal.items.values())[0]["status"] == "cancelled"
