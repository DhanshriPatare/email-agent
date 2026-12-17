"""Turn Gmail-label exports into WEAK training labels.

Each Gmail label you export (Takeout makes one .mbox per label) becomes one of our labels.
An email that sits in two exported labels gets both. Duplicates are merged by Message-ID.

    python -m src.data.from_labeled_mboxes \
        meeting=Meeting.mbox deadline_form=Deadline.mbox reply_needed=Reply.mbox fyi=FYI.mbox \
        --out data/real/emails_weak.csv --redact

WEAK = decided by your keyword rules, not by you reading each email.
Use this file for TRAINING only. Test on emails you labelled by hand.
"""
import argparse
import csv
import hashlib
import mailbox
from datetime import timezone
from email.utils import parsedate_to_datetime
from pathlib import Path

from src.common.schema import COLUMNS, LABELS
from src.data.from_mbox import EMAIL_RE, PHONE_RE, PREFIX_RE, clean, decode, get_body


def collect(pairs, redact=False):
    merged = {}
    for label, path in pairs:
        for msg in mailbox.mbox(path):
            subject, sender = decode(msg.get("Subject")), decode(msg.get("From"))
            try:
                ts = parsedate_to_datetime(msg.get("Date"))
                ts = ts.astimezone(timezone.utc).replace(tzinfo=None) if ts.tzinfo else ts
            except (TypeError, ValueError):
                continue
            body = clean(get_body(msg))
            if not body:
                continue
            key = msg.get("Message-ID") or hashlib.md5(f"{sender}{ts}{subject}".encode()).hexdigest()
            if key not in merged:
                if redact:
                    subject, body = (PHONE_RE.sub("<PHONE>", EMAIL_RE.sub("<EMAIL>", s)) for s in (subject, body))
                thread = msg.get("X-GM-THRID") or PREFIX_RE.sub("", subject).strip().lower() or "no-subject"
                merged[key] = {"thread_id": f"t_{thread}", "timestamp": ts.isoformat(), "sender": sender,
                               "subject": subject, "body": body, "labels": set()}
            merged[key]["labels"].add(label)
    rows = []
    for i, r in enumerate(merged.values(), 1):
        r["email_id"] = f"w{i:05d}"
        r["labels"] = "|".join(sorted(r["labels"], key=LABELS.index))
        rows.append(r)
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("pairs", nargs="+", help="label=path/to/file.mbox")
    ap.add_argument("--out", default="data/real/emails_weak.csv")
    ap.add_argument("--redact", action="store_true")
    a = ap.parse_args()
    pairs = []
    for p in a.pairs:
        label, path = p.split("=", 1)
        if label not in LABELS:
            raise SystemExit(f"Unknown label '{label}'. Use one of {LABELS}")
        pairs.append((label, path))
    rows = collect(pairs, a.redact)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {len(rows)} emails -> {a.out}")
