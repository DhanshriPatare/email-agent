"""The executor's backend for Google: events go to Calendar, reply drafts go to Gmail Drafts."""
from __future__ import annotations


class GoogleBackend:
    def __init__(self, gmail, calendar):
        self.gmail, self.calendar = gmail, calendar

    def apply(self, kind, action, payload):
        if kind == "reply_draft":
            return {"backend": "gmail_draft", **self.gmail.create_draft(
                payload.get("thread_id"), payload["to"], payload["subject"], payload["draft"], payload.get("in_reply_to"))}
        if action == "cancel":
            return self.calendar.cancel(kind, payload)
        return self.calendar.upsert(kind, payload)


class Recorder:
    """Used for the PREVIEW: looks like Gmail/Calendar for writes but only remembers what it was asked to do."""

    def __init__(self):
        self.actions = []

    def ensure_labels(self, names):
        return {n: n for n in names}

    def add_labels(self, msg_id, label_ids):
        self.actions.append(("label", msg_id, list(label_ids)))

    def create_draft(self, *args, **kwargs):
        self.actions.append(("draft", args))
        return {"draft_id": "preview"}

    def apply(self, kind, action, payload):
        self.actions.append((kind, action, payload.get("title") or payload.get("subject")))
        return {"backend": "preview"}
