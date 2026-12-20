"""Turn one email into structured fields the approval queue can use.

    extract_fields(subject, body, received=datetime, labels=["meeting"])
"""
from __future__ import annotations

from datetime import datetime

from src.extract.rules import best_datetime, extract_mentions, find_links, resolve_date


def extract_fields(subject: str, body: str, received: datetime | None = None, labels=()) -> dict:
    text = f"{subject}\n{body}" if subject else body
    base = (received or datetime.now()).date()
    mentions = extract_mentions(text)
    when = best_datetime(mentions, base)
    links = find_links(text)
    resolved = {resolve_date(m, base) for m in mentions if m.kind == "date"} - {None}

    reasons = []
    if "meeting" in labels and when["date"] is None:
        reasons.append("meeting email but no date could be read")
    if "deadline_form" in labels and when["date"] is None:
        reasons.append("deadline email but no date could be read")
    if when["date_approx"]:
        reasons.append("date is approximate (for example 'end of the week'); please confirm it")
    if when["time_approx"]:
        reasons.append("time of day is approximate (for example 'this morning'); please confirm it")
    if len(resolved) > 1:
        reasons.append("several different dates mentioned")
    return {"when": when, "links": links,
            "dates": [m.text for m in mentions if m.kind == "date"],
            "times": [m.text for m in mentions if m.kind == "time"],
            "needs_review": bool(reasons), "review_reasons": reasons}
