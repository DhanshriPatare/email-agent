"""Convert a Gmail Takeout .mbox file into our CSV format (labels left blank).

    python -m src.data.from_mbox ~/Downloads/All_mail.mbox \
        --out data/real/emails_raw.csv --after 2025-01-01 --redact \
        --exclude-sender "@some-company.com"

Everything stays on your machine. data/real/ is gitignored.
"""
import argparse
import csv
import html
import mailbox
import re
from datetime import timezone
from email.header import decode_header, make_header
from email.utils import parsedate_to_datetime
from pathlib import Path

import pandas as pd

from src.common.schema import COLUMNS

TAG_RE = re.compile(r"<[^>]+>")
EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
PHONE_RE = re.compile(r"(?<!\d)\+?\d[\d\s-]{8,}\d(?!\d)")
PREFIX_RE = re.compile(r"^\s*((re|fwd|fw)\s*:\s*)+", re.I)


def decode(value) -> str:
    return str(make_header(decode_header(value))) if value else ""


def get_body(msg) -> str:
    plain = html_text = None
    parts = msg.walk() if msg.is_multipart() else [msg]
    for part in parts:
        if part.get_content_disposition() == "attachment":
            continue
        ctype = part.get_content_type()
        if ctype not in ("text/plain", "text/html"):
            continue
        payload = part.get_payload(decode=True)
        if payload is None:
            continue
        text = payload.decode(part.get_content_charset() or "utf-8", errors="replace")
        if ctype == "text/plain" and plain is None:
            plain = text
        elif ctype == "text/html" and html_text is None:
            html_text = html.unescape(TAG_RE.sub(" ", text))
    return plain or html_text or ""


def clean(text: str, limit: int = 2000) -> str:
    lines = [ln for ln in text.splitlines() if not ln.lstrip().startswith(">")]  # drop quoted replies
    return re.sub(r"\s+", " ", " ".join(lines)).strip()[:limit]


def convert(mbox_path, after=None, exclude=(), redact=False, limit=None):
    rows, cutoff = [], pd.Timestamp(after) if after else None
    for msg in mailbox.mbox(mbox_path):
        sender = decode(msg.get("From"))
        if any(x.lower() in sender.lower() for x in exclude):
            continue
        try:
            ts = parsedate_to_datetime(msg.get("Date"))
            ts = ts.astimezone(timezone.utc).replace(tzinfo=None) if ts.tzinfo else ts
        except (TypeError, ValueError):
            continue
        if cutoff is not None and pd.Timestamp(ts) < cutoff:
            continue
        subject, body = decode(msg.get("Subject")), clean(get_body(msg))
        if not body:
            continue
        if redact:
            subject, body = (PHONE_RE.sub("<PHONE>", EMAIL_RE.sub("<EMAIL>", s)) for s in (subject, body))
        thread = msg.get("X-GM-THRID") or PREFIX_RE.sub("", subject).strip().lower() or "no-subject"
        rows.append({"thread_id": f"t_{thread}", "timestamp": ts.isoformat(), "sender": sender,
                     "subject": subject, "body": body, "labels": ""})
        if limit and len(rows) >= limit:
            break
    for i, r in enumerate(rows, 1):
        r["email_id"] = f"r{i:05d}"
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mbox")
    ap.add_argument("--out", default="data/real/emails_raw.csv")
    ap.add_argument("--after", help="only emails on/after this date, e.g. 2025-01-01")
    ap.add_argument("--exclude-sender", action="append", default=[],
                    help="skip senders containing this text (repeatable) - use for internship/company mail")
    ap.add_argument("--redact", action="store_true", help="mask email addresses and phone numbers")
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    rows = convert(a.mbox, a.after, a.exclude_sender, a.redact, a.limit)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {len(rows)} emails -> {a.out}")
