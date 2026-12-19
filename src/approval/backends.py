"""Where approved actions actually go.

Every backend has one method: apply(kind, action, payload) -> dict, and it is IDEMPOTENT: calling it twice
with the same payload leaves the same result (the payload carries a stable 'uid').

  FakeCalendar - in memory, for tests and demos
  FileBackend  - writes standard .ics files (calendar events and tasks) and .txt reply drafts.
                 Import an .ics into Google Calendar or Outlook; the stable UID means re-importing an
                 updated file changes the same event instead of creating a duplicate.
A live Google Calendar backend can be added later with the same interface.
"""
from __future__ import annotations

import os
import re
import tempfile
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path


class FakeCalendar:
    def __init__(self):
        self.items, self.calls = {}, 0

    def apply(self, kind, action, payload):
        self.calls += 1
        uid = payload["uid"]
        if action == "cancel":
            if uid in self.items:
                self.items[uid]["status"] = "cancelled"
        else:
            self.items[uid] = {"kind": kind, **payload, "status": "active"}
        return {"backend": "fake", "uid": uid, "action": action}


def esc(text: str) -> str:
    return (str(text).replace("\\", "\\\\").replace(";", "\\;").replace(",", "\\,")
            .replace("\r\n", "\\n").replace("\n", "\\n").replace("\r", "\\n"))


def fold(line: str) -> str:
    """RFC 5545: lines are at most 75 octets; continuation lines start with a space."""
    raw, out, limit = line.encode("utf-8"), [], 75
    while len(raw) > limit:
        cut = limit
        while (raw[cut] & 0xC0) == 0x80:                 # never split a multi-byte character
            cut -= 1
        out.append(raw[:cut].decode("utf-8"))
        raw, limit = raw[cut:], 74
    out.append(raw.decode("utf-8"))
    return "\r\n ".join(out)


def build_ics(kind: str, action: str, p: dict, sequence: int) -> str:
    cancelled = action == "cancel"
    comp = "VTODO" if kind == "task" else "VEVENT"
    dkey, tkey = ("due_date", "due_time") if kind == "task" else ("date", "time")
    d = date.fromisoformat(p[dkey])
    t = time.fromisoformat(p[tkey]) if p.get(tkey) else None
    lines = ["BEGIN:VCALENDAR", "VERSION:2.0", "PRODID:-//email-agent//EN", "CALSCALE:GREGORIAN",
             "METHOD:CANCEL" if cancelled else "METHOD:PUBLISH", f"BEGIN:{comp}", f"UID:{p['uid']}",
             f"DTSTAMP:{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}", f"SEQUENCE:{sequence}",
             f"SUMMARY:{esc(p['title'])}"]
    if kind == "task":
        lines.append(f"DUE:{datetime.combine(d, t):%Y%m%dT%H%M%S}" if t else f"DUE;VALUE=DATE:{d:%Y%m%d}")
        lines.append("STATUS:CANCELLED" if cancelled else "STATUS:NEEDS-ACTION")
    else:
        if t:
            start = datetime.combine(d, t)
            lines += [f"DTSTART:{start:%Y%m%dT%H%M%S}", f"DTEND:{start + timedelta(hours=1):%Y%m%dT%H%M%S}"]
        else:
            lines += [f"DTSTART;VALUE=DATE:{d:%Y%m%d}", f"DTEND;VALUE=DATE:{d + timedelta(days=1):%Y%m%d}"]
        lines.append("STATUS:CANCELLED" if cancelled else "STATUS:CONFIRMED")
    if p.get("link"):
        lines += [f"URL:{p['link']}", f"DESCRIPTION:{esc('Link: ' + p['link'])}"]
    lines += [f"END:{comp}", "END:VCALENDAR"]
    return "\r\n".join(fold(x) for x in lines) + "\r\n"


class FileBackend:
    def __init__(self, out_dir):
        self.dir = Path(out_dir)

    def _write(self, path: Path, text: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=path.parent)
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
            f.write(text)
        os.replace(tmp, path)                            # atomic: never a half-written file

    def apply(self, kind, action, payload):
        name = payload["uid"].split("@")[0]
        if kind == "reply_draft":
            path = self.dir / "drafts" / f"{name}.txt"
            self._write(path, f"To: {payload['to']}\nSubject: {payload['subject']}\n\n{payload['draft']}\n")
            return {"backend": "file", "path": str(path), "action": action}
        path = self.dir / "calendar" / f"{name}.ics"
        seq = 0
        if path.exists():
            found = re.search(r"SEQUENCE:(\d+)", path.read_text(encoding="utf-8"))
            seq = int(found.group(1)) if found else 0
            if action != "create":                       # a retried 'create' must not bump the version
                seq += 1
        self._write(path, build_ics(kind, action, payload, seq))
        return {"backend": "file", "path": str(path), "action": action, "sequence": seq}
