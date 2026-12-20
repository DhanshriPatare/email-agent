import base64
import re
from pathlib import Path

import pytest

from src.gmail.backend import GoogleBackend
from src.gmail.calendar_api import GoogleCalendarApi, event_body, event_id
from src.gmail.gmail_api import GmailApi, extract_body, normalize


def b64(text):
    return base64.urlsafe_b64encode(text.encode()).decode().rstrip("=")


# ---------- reading mail ----------
def test_extract_body_prefers_plain_text_and_skips_attachments():
    payload = {"mimeType": "multipart/mixed", "parts": [
        {"mimeType": "multipart/alternative", "parts": [
            {"mimeType": "text/plain", "body": {"data": b64("Meet Thursday at 4 pm\n> old quote")}},
            {"mimeType": "text/html", "body": {"data": b64("<p>HTML version</p>")}}]},
        {"mimeType": "text/plain", "filename": "notes.txt", "body": {"data": b64("attachment text")}}]}
    assert extract_body(payload) == "Meet Thursday at 4 pm"


def test_extract_body_falls_back_to_html():
    payload = {"mimeType": "text/html", "body": {"data": b64("<div>Due <b>Friday</b> &amp; Monday</div>")}}
    assert "Due" in extract_body(payload) and "<" not in extract_body(payload) and "& Monday" in extract_body(payload)


def test_normalize_a_gmail_message():
    msg = {"id": "m1", "threadId": "t1", "internalDate": "1736157600000",
           "payload": {"headers": [{"name": "From", "value": "Ana <ana@x.com>"}, {"name": "Subject", "value": "Plan"},
                                   {"name": "Message-ID", "value": "<abc@mail>"}],
                       "mimeType": "text/plain", "body": {"data": b64("Hello")}}}
    e = normalize(msg)
    assert (e["email_id"], e["thread_id"], e["subject"], e["body"], e["message_id"]) == ("m1", "t1", "Plan", "Hello", "<abc@mail>")
    assert e["timestamp"] == "2025-01-06T10:00:00" and e["sender"] == "Ana <ana@x.com>"


# ---------- a stub 'service' that records calls ----------
class Stub:
    def __init__(self, responses, log, path="", kw=None):
        self.responses, self.log, self.path, self.kw = responses, log, path, kw or {}

    def __getattr__(self, name):
        if name == "execute":
            return self._execute
        return Stub(self.responses, self.log, f"{self.path}.{name}".lstrip("."))

    def __call__(self, **kw):
        self.kw = kw
        return self

    def _execute(self):
        self.log.append((self.path, self.kw))
        out = self.responses.get(self.path, {})
        out = out(self.kw) if callable(out) else out
        if isinstance(out, Exception):
            raise out
        return out


def stub(responses=None):
    log = []
    return Stub(responses or {}, log), log


class Conflict(Exception):
    def __init__(self, status):
        self.resp = type("R", (), {"status": status})()


def test_list_ids_is_oldest_first():
    svc, log = stub({"users.messages.list": {"messages": [{"id": "new"}, {"id": "old"}]}})
    assert GmailApi(svc).list_ids("in:inbox", 10) == ["old", "new"]
    assert log[0][1] == {"userId": "me", "q": "in:inbox", "maxResults": 10}


def test_ensure_labels_creates_only_the_missing_ones():
    svc, log = stub({"users.labels.list": {"labels": [{"name": "Agent/Meeting", "id": "L1"}]},
                     "users.labels.create": lambda kw: {"id": "L_" + kw["body"]["name"]}})
    ids = GmailApi(svc).ensure_labels(["Agent/Meeting", "Agent/Reply"])
    assert ids == {"Agent/Meeting": "L1", "Agent/Reply": "L_Agent/Reply"}
    assert [p for p, _ in log].count("users.labels.create") == 1


def test_add_labels_only_adds():
    svc, log = stub()
    GmailApi(svc).add_labels("m1", ["L1", "L2"])
    assert log[0] == ("users.messages.modify", {"userId": "me", "id": "m1", "body": {"addLabelIds": ["L1", "L2"]}})


def test_draft_is_a_proper_reply_in_the_same_thread():
    svc, log = stub({"users.drafts.create": {"id": "d1"}})
    out = GmailApi(svc).create_draft("18c2f0a1b2c3d4e5", "ana@x.com", "Re: Plan", "Thanks, will do.", "<abc@mail>")
    assert out == {"draft_id": "d1"} and log[0][0] == "users.drafts.create"
    message = log[0][1]["body"]["message"]
    assert message["threadId"] == "18c2f0a1b2c3d4e5"
    raw = base64.urlsafe_b64decode(message["raw"] + "==").decode()
    for needle in ("To: ana@x.com", "Subject: Re: Plan", "In-Reply-To: <abc@mail>", "References: <abc@mail>", "Thanks, will do."):
        assert needle in raw


def test_non_gmail_thread_ids_are_not_sent_as_thread_ids():
    svc, log = stub({"users.drafts.create": {"id": "d1"}})
    GmailApi(svc).create_draft("t_some csv id", "a@x.com", "Re: x", "hi")
    assert "threadId" not in log[0][1]["body"]["message"]


def test_nothing_in_this_project_can_send_mail():
    """Google has no draft-only permission, so this test is the guard: no send call may ever be added."""
    root = Path(__file__).resolve().parents[1] / "src"
    pattern = re.compile(r"\.send\(|\.send_message\(|sendmail|drafts\(\)\.send|messages\(\)\.send|smtplib")
    offenders = [str(p) for p in root.rglob("*.py") if pattern.search(p.read_text(encoding="utf-8"))]
    assert offenders == []


# ---------- calendar ----------
TIMED = {"uid": "u1@email-agent", "title": "Review", "date": "2030-01-09", "time": "16:00", "link": "https://zoom.us/j/1",
         "thread_id": "18c2f0a1b2c3d4e5"}


def test_event_id_uses_only_allowed_characters():
    assert re.fullmatch(r"[a-v0-9]{5,1024}", event_id("anything@email-agent")) and event_id("a") != event_id("b")


def test_timed_event_is_tentative_and_has_a_time_zone():
    b = event_body("calendar_event", TIMED, "Asia/Kolkata")
    assert b["status"] == "tentative" and b["summary"] == "Review"
    assert b["start"] == {"dateTime": "2030-01-09T16:00:00", "timeZone": "Asia/Kolkata"}
    assert b["end"]["dateTime"] == "2030-01-09T17:00:00"
    assert "mail.google.com/mail/u/0/#all/18c2f0a1b2c3d4e5" in b["description"] and "https://zoom.us/j/1" in b["description"]
    assert b["extendedProperties"]["private"]["email_agent_uid"] == "u1@email-agent"


def test_all_day_event_task_and_cancel():
    b = event_body("calendar_event", {**TIMED, "time": None}, "Asia/Kolkata")
    assert b["start"] == {"date": "2030-01-09"} and b["end"] == {"date": "2030-01-10"}
    t = event_body("task", {"uid": "u2", "title": "Fill form", "due_date": "2030-01-12", "due_time": None}, "Asia/Kolkata")
    assert t["summary"] == "Due: Fill form"
    assert event_body("calendar_event", TIMED, "Asia/Kolkata", cancelled=True)["status"] == "cancelled"


def test_calendar_is_created_once_and_remembered(tmp_path):
    svc, log = stub({"calendars.insert": {"id": "cal-42"}})
    f = tmp_path / "calendar_id.txt"
    assert GoogleCalendarApi(svc, id_file=str(f)).ensure_calendar() == "cal-42"
    svc2, log2 = stub()
    assert GoogleCalendarApi(svc2, id_file=str(f)).ensure_calendar() == "cal-42" and log2 == []


def test_creating_the_same_event_twice_updates_instead_of_duplicating(tmp_path):
    state = {"n": 0}

    def insert(kw):
        state["n"] += 1
        return Conflict(409) if state["n"] > 1 else {"id": kw["body"]["id"], "htmlLink": "https://cal/x"}
    svc, log = stub({"events.insert": insert, "events.update": {"id": "same"}})
    cal = GoogleCalendarApi(svc, id_file=str(tmp_path / "c.txt"))
    cal._id = "cal-1"
    cal.upsert("calendar_event", TIMED)
    cal.upsert("calendar_event", TIMED)
    assert [p for p, _ in log] == ["events.insert", "events.insert", "events.update"]
    assert log[1][1]["body"]["id"] == log[2][1]["eventId"]


def test_other_google_errors_are_not_swallowed(tmp_path):
    svc, _ = stub({"events.insert": Conflict(500)})
    cal = GoogleCalendarApi(svc, id_file=str(tmp_path / "c.txt"))
    cal._id = "cal-1"
    with pytest.raises(Conflict):
        cal.upsert("calendar_event", TIMED)


def test_cancel_ignores_missing_events_but_not_other_errors(tmp_path):
    cal = GoogleCalendarApi(stub({"events.patch": Conflict(404)})[0], id_file=str(tmp_path / "c.txt"))
    cal._id = "cal-1"
    assert cal.cancel("calendar_event", TIMED)["cancelled"] is True
    cal2 = GoogleCalendarApi(stub({"events.patch": Conflict(500)})[0], id_file=str(tmp_path / "c.txt"))
    cal2._id = "cal-1"
    with pytest.raises(Conflict):
        cal2.cancel("calendar_event", TIMED)


def test_backend_routes_drafts_to_gmail_and_events_to_calendar():
    from src.gmail.fakes import FakeGmail, FakeGoogleCalendar
    gm, cal = FakeGmail(), FakeGoogleCalendar()
    backend = GoogleBackend(gm, cal)
    backend.apply("reply_draft", "create", {"uid": "d", "to": "a@x.com", "subject": "Re: x", "draft": "hi", "thread_id": "t"})
    backend.apply("calendar_event", "create", TIMED)
    backend.apply("calendar_event", "cancel", TIMED)
    assert len(gm.drafts) == 1 and cal.events["u1@email-agent"]["status"] == "cancelled"


# ---------- every request is built against Google's REAL API definitions (no network) ----------
def test_requests_match_the_real_google_api_definitions(tmp_path, monkeypatch):
    pytest.importorskip("googleapiclient")
    import httplib2
    from google.auth.credentials import AnonymousCredentials
    from googleapiclient.discovery import build
    from googleapiclient.errors import HttpError
    from googleapiclient.http import HttpRequest

    seen = []
    state = {"event_posts": 0}

    def fake_execute(self, http=None, num_retries=0):
        seen.append((self.method, self.uri.split("?")[0].split("googleapis.com")[1]))
        path = self.uri.split("?")[0]
        if path.endswith("/profile"):
            return {"emailAddress": "me@x.com"}
        if path.endswith("/messages"):
            return {"messages": [{"id": "a"}]}
        if path.endswith("/labels"):
            return {"labels": []} if self.method == "GET" else {"id": "Label_9"}
        if path.endswith("/drafts"):
            return {"id": "d1"}
        if path.endswith("/calendars"):
            return {"id": "cal-1"}
        if path.endswith("/events") and self.method == "POST":
            state["event_posts"] += 1
            if state["event_posts"] > 1:
                raise HttpError(httplib2.Response({"status": 409}), b"{}")
            return {"id": "e", "htmlLink": "https://cal"}
        return {}

    monkeypatch.setattr(HttpRequest, "execute", fake_execute)
    creds = AnonymousCredentials()
    gmail = GmailApi(build("gmail", "v1", credentials=creds, cache_discovery=False))
    cal = GoogleCalendarApi(build("calendar", "v3", credentials=creds, cache_discovery=False), id_file=str(tmp_path / "c.txt"))

    assert gmail.profile() == "me@x.com" and gmail.list_ids("in:inbox", 5) == ["a"]
    gmail.ensure_labels(["Agent/Meeting"])
    gmail.add_labels("a", ["Label_9"])
    gmail.create_draft("18c2f0a1b2c3d4e5", "a@x.com", "Re: x", "hi")
    cal.upsert("calendar_event", TIMED)
    cal.upsert("calendar_event", TIMED)                      # second one hits the 409 path
    cal.cancel("calendar_event", TIMED)
    methods = {(m, p.split("/", 3)[-1] if "/users/me/" in p else p) for m, p in seen}
    assert ("POST", "/calendar/v3/calendars") in {(m, p) for m, p in seen}
    assert any(p.endswith("/events") and m == "POST" for m, p in seen)
    assert any(m == "PUT" and "/events/" in p for m, p in seen)          # the update after the conflict
    assert any(m == "PATCH" and "/events/" in p for m, p in seen)        # the cancel
