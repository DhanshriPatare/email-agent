"""An in-memory Gmail for tests: same interface as GmailApi."""
from __future__ import annotations


class FakeGmail:
    def __init__(self, emails=()):
        self.emails = {e["email_id"]: e for e in emails}
        self.labels, self.applied, self.drafts, self.calls = {}, {}, [], 0

    def profile(self):
        return "me@example.com"

    def list_ids(self, query, max_results):
        return list(self.emails)[:max_results]

    def get_email(self, msg_id):
        return self.emails[msg_id]

    def ensure_labels(self, names):
        for n in names:
            self.labels.setdefault(n, f"L_{n}")
        return {n: self.labels[n] for n in names}

    def add_labels(self, msg_id, label_ids):
        self.calls += 1
        self.applied.setdefault(msg_id, set()).update(label_ids)

    def create_draft(self, thread_id, to, subject, body, in_reply_to=None):
        self.calls += 1
        self.drafts.append({"thread_id": thread_id, "to": to, "subject": subject, "body": body})
        return {"draft_id": f"d{len(self.drafts)}"}


class FakeGoogleCalendar:
    """In-memory stand-in for GoogleCalendarApi."""

    def __init__(self):
        self.events = {}

    def upsert(self, kind, payload):
        self.events[payload["uid"]] = {"kind": kind, **payload, "status": "tentative"}
        return {"backend": "fake_calendar"}

    def cancel(self, kind, payload):
        if payload["uid"] in self.events:
            self.events[payload["uid"]]["status"] = "cancelled"
        return {"backend": "fake_calendar", "cancelled": True}
