"""Google Calendar: tentative events on ONE separate calendar that this app creates.

Event ids are derived from the proposal's stable uid, so creating the same event twice cannot duplicate it:
the second insert answers 409 and we update the existing event instead.
"""
from __future__ import annotations

import hashlib
from datetime import date, datetime, time, timedelta
from pathlib import Path


def event_id(uid: str) -> str:
    """Calendar ids may only use the characters a-v and 0-9; hex digits qualify."""
    return hashlib.sha256(uid.encode()).hexdigest()[:40]


def _status(exc):
    return getattr(exc, "status_code", None) or getattr(getattr(exc, "resp", None), "status", None)


def event_body(kind: str, payload: dict, tz: str, cancelled: bool = False) -> dict:
    d_key, t_key = ("due_date", "due_time") if kind == "task" else ("date", "time")
    d, t = date.fromisoformat(payload[d_key]), payload.get(t_key)
    if t:
        start = datetime.combine(d, time.fromisoformat(t))
        span = timedelta(minutes=30) if kind == "task" else timedelta(hours=1)
        when = {"start": {"dateTime": start.isoformat(), "timeZone": tz},
                "end": {"dateTime": (start + span).isoformat(), "timeZone": tz}}
    else:
        when = {"start": {"date": d.isoformat()}, "end": {"date": (d + timedelta(days=1)).isoformat()}}
    notes = ["Created by email-agent. Tentative: please check it."]
    if payload.get("thread_id"):
        notes.append(f"Email: https://mail.google.com/mail/u/0/#all/{payload['thread_id']}")
    if payload.get("link"):
        notes.append(f"Link: {payload['link']}")
    return {"summary": ("Due: " if kind == "task" else "") + payload["title"], "description": "\n".join(notes),
            "status": "cancelled" if cancelled else "tentative", **when,
            "extendedProperties": {"private": {"email_agent_uid": payload["uid"]}}}


class GoogleCalendarApi:
    def __init__(self, service, calendar_name="Email Agent", tz="Asia/Kolkata", id_file="secrets/calendar_id.txt"):
        self.s, self.name, self.tz, self.id_file, self._id = service, calendar_name, tz, Path(id_file), None

    def ensure_calendar(self) -> str:
        if self._id:
            return self._id
        if self.id_file.exists():
            self._id = self.id_file.read_text().strip()
        else:                                                  # first run: make the separate calendar
            self._id = self.s.calendars().insert(body={"summary": self.name, "timeZone": self.tz}).execute()["id"]
            self.id_file.parent.mkdir(parents=True, exist_ok=True)
            self.id_file.write_text(self._id)
        return self._id

    def upsert(self, kind: str, payload: dict) -> dict:
        cal, eid = self.ensure_calendar(), event_id(payload["uid"])
        body = event_body(kind, payload, self.tz)
        try:
            res = self.s.events().insert(calendarId=cal, body={**body, "id": eid}).execute()
        except Exception as e:                                 # noqa: BLE001
            if _status(e) != 409:
                raise
            res = self.s.events().update(calendarId=cal, eventId=eid, body=body).execute()   # already there
        return {"backend": "google_calendar", "event_id": eid, "link": res.get("htmlLink")}

    def cancel(self, kind: str, payload: dict) -> dict:
        cal, eid = self.ensure_calendar(), event_id(payload["uid"])
        try:
            self.s.events().patch(calendarId=cal, eventId=eid, body={"status": "cancelled"}).execute()
        except Exception as e:                                 # noqa: BLE001
            if _status(e) != 404:                              # nothing to cancel is fine
                raise
        return {"backend": "google_calendar", "event_id": eid, "cancelled": True}
