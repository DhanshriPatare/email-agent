"""Gmail, behind one small interface (list / read / label / draft).

The class takes an already-built Google `service`, so tests can hand it a stub. There is deliberately no
method that sends mail: drafts are only ever CREATED, and you press Send yourself.
"""
from __future__ import annotations

import base64
import html
import re
from datetime import datetime, timezone
from email.message import EmailMessage

from src.data.from_mbox import TAG_RE, clean

HEX_ID = re.compile(r"^[0-9a-f]{10,}$")


def _b64(data: str) -> str:
    return base64.urlsafe_b64decode(data + "=" * (-len(data) % 4)).decode("utf-8", errors="replace")


def _walk(part):
    yield part
    for sub in part.get("parts", []) or []:
        yield from _walk(sub)


def extract_body(payload: dict) -> str:
    plain = html_text = None
    for part in _walk(payload):
        data = (part.get("body") or {}).get("data")
        if not data or part.get("filename"):
            continue
        mime = part.get("mimeType", "")
        if mime == "text/plain" and plain is None:
            plain = _b64(data)
        elif mime == "text/html" and html_text is None:
            html_text = html.unescape(TAG_RE.sub(" ", _b64(data)))
    return clean(plain or html_text or "")


def normalize(msg: dict) -> dict:
    """A raw Gmail API message -> the dict the rest of the project uses."""
    headers = {h["name"].lower(): h["value"] for h in msg.get("payload", {}).get("headers", [])}
    ts = datetime.fromtimestamp(int(msg["internalDate"]) / 1000, tz=timezone.utc).replace(tzinfo=None)
    return {"email_id": msg["id"], "thread_id": msg["threadId"], "timestamp": ts.isoformat(),
            "sender": headers.get("from", ""), "subject": headers.get("subject", ""),
            "body": extract_body(msg.get("payload", {})), "message_id": headers.get("message-id")}


class GmailApi:
    def __init__(self, service):
        self.s = service

    def profile(self) -> str:
        return self.s.users().getProfile(userId="me").execute()["emailAddress"]

    def list_ids(self, query: str, max_results: int) -> list[str]:
        res = self.s.users().messages().list(userId="me", q=query, maxResults=max_results).execute()
        return [m["id"] for m in res.get("messages", [])][::-1]          # oldest first

    def get_email(self, msg_id: str) -> dict:
        return normalize(self.s.users().messages().get(userId="me", id=msg_id, format="full").execute())

    def ensure_labels(self, names: list[str]) -> dict:
        have = {l["name"]: l["id"] for l in self.s.users().labels().list(userId="me").execute().get("labels", [])}
        for name in names:
            if name not in have:
                made = self.s.users().labels().create(userId="me", body={
                    "name": name, "labelListVisibility": "labelShow", "messageListVisibility": "show"}).execute()
                have[name] = made["id"]
        return {n: have[n] for n in names}

    def add_labels(self, msg_id: str, label_ids: list[str]) -> None:
        self.s.users().messages().modify(userId="me", id=msg_id, body={"addLabelIds": list(label_ids)}).execute()

    def create_draft(self, thread_id, to, subject, body, in_reply_to=None) -> dict:
        msg = EmailMessage()
        msg["To"], msg["Subject"] = to, subject
        if in_reply_to:
            msg["In-Reply-To"] = msg["References"] = in_reply_to
        msg.set_content(body)
        message = {"raw": base64.urlsafe_b64encode(msg.as_bytes()).decode()}
        if thread_id and HEX_ID.match(str(thread_id)):                    # only real Gmail thread ids
            message["threadId"] = thread_id
        made = self.s.users().drafts().create(userId="me", body={"message": message}).execute()
        return {"draft_id": made.get("id")}
