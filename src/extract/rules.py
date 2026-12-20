"""Rule-based extraction of dates, times and links from email text.

Why rules first: they are fast, free, explainable and easy to test. An LLM (llm_fallback.py) is only
for what rules cannot read. The assumptions are written down, not hidden:
  * numeric dates are DAY-first (06/01/2025 = 6 Jan 2025), the Indian convention
  * 'EOD' / 'end of day' = 23:59 (a deadline reading)
  * a weekday name means the first such day on or after the email's date; 'next X' = that weekday in
    the following calendar week (weeks start on Monday)
  * a month+day with no year means the nearest such date that is not clearly in the past
  * there are no time zones: everything is the sender's local time
  * APPROXIMATE phrases are understood but flagged for review, never trusted silently:
      'this/tomorrow morning|afternoon|evening|night'  -> 09:00 / 14:00 / 18:00 / 21:00
      'end of the week' -> that Friday     'end of the month' -> last day     'next week' -> its Monday
      'next month' -> its 1st
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date, time, timedelta

MONTHS = {"january": 1, "jan": 1, "february": 2, "feb": 2, "march": 3, "mar": 3, "april": 4, "apr": 4,
          "may": 5, "june": 6, "jun": 6, "july": 7, "jul": 7, "august": 8, "aug": 8, "september": 9,
          "sept": 9, "sep": 9, "october": 10, "oct": 10, "november": 11, "nov": 11, "december": 12, "dec": 12}
_WD_INDEX = {"mon": 0, "tue": 1, "wed": 2, "thu": 3, "fri": 4, "sat": 5, "sun": 6}

_MONTH = "|".join(sorted(MONTHS, key=len, reverse=True))
_WD_FULL = "monday|tuesday|wednesday|thursday|friday|saturday|sunday"
_WD_ABBR = "tues|thurs|thur|mon|tue|wed|thu|fri|sat|sun"
_ORD = r"(?:st|nd|rd|th)?"
_F = re.I

P_WEEKDAY = re.compile(
    rf"\b(?:(this|next|coming|upcoming)\s+)?({_WD_FULL}|(?:{_WD_ABBR})(?=\.|,?\s+\d|,?\s+(?:{_MONTH})\b|\s+(?:at|on|by)\b))\b", _F)
P_DAY_MONTH = re.compile(rf"\b(\d{{1,2}}){_ORD}\s+(?:of\s+)?({_MONTH})\b(?:,?\s+(\d{{4}}))?", _F)
P_MONTH_DAY = re.compile(rf"\b({_MONTH})\.?\s+(\d{{1,2}}){_ORD}\b(?:,?\s+(\d{{4}}))?", _F)
P_ISO = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")
P_NUMERIC = re.compile(r"\b(\d{1,2})/(\d{1,2})(?:/(\d{2,4}))?\b|\b(\d{1,2})[.-](\d{1,2})[.-](\d{2,4})\b")
P_RELATIVE = re.compile(r"\b(day after tomorrow|tomorrow|today|tonight|yesterday)\b", _F)
_NUMWORDS = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
             "eight": 8, "nine": 9, "ten": 10}
P_IN_N = re.compile(rf"\b(?:in|within)\s+(\d{{1,2}}|{'|'.join(_NUMWORDS)})\s+(days?|weeks?)\b", _F)
P_PART_OF_DAY = re.compile(r"\b(this|tomorrow|yesterday)\s+(morning|afternoon|evening|night)\b", _F)
P_END_OF = re.compile(r"\b(?:the\s+)?end\s+of\s+(?:the\s+|this\s+)?(week|month)\b|\beow\b", _F)
P_NEXT = re.compile(r"\bnext\s+(week|month)\b", _F)
P_RANGE = re.compile(r"\b(\d{1,2})(?::(\d{2}))?\s*(?:-|–|—|to)\s*(\d{1,2})(?::(\d{2}))?\s*([ap])\.?m\b", _F)
P_AMPM = re.compile(r"\b(\d{1,2})(?:[:.](\d{2}))?\s*([ap])\.?m\b", _F)
P_24H = re.compile(r"(?<![\d:])([01]?\d|2[0-3]):([0-5]\d)(?![\d:]|\s*[ap]\.?m\b)", _F)
P_NOON = re.compile(r"\b(noon|midnight)\b", _F)
P_EOD = re.compile(r"\b(eod|end of (?:the )?day|cob|close of business)\b", _F)
P_URL = re.compile(r"(?:https?://|www\.)[^\s<>\"'\]]+", _F)


@dataclass
class Mention:
    kind: str                      # 'date' or 'time'
    text: str
    start: int
    end: int
    rule: str
    parts: dict = field(default_factory=dict)


# ---------- builders: regex match -> parsed parts (None = not a real date/time) ----------
def _ymd(year, month, day):
    if not (1 <= day <= 31 and 1 <= month <= 12):
        return None
    year = int(year) if year else None
    if year is not None:
        year = year + 2000 if year < 100 else year
        if not 1990 <= year <= 2100:
            return None
    return {"year": year, "month": month, "day": day}


def _b_weekday(m):
    return {"weekday": _WD_INDEX[m.group(2).lower()[:3]], "modifier": (m.group(1) or "").lower() or None}


def _b_day_month(m):
    return _ymd(m.group(3), MONTHS[m.group(2).lower()], int(m.group(1)))


def _b_month_day(m):
    return _ymd(m.group(3), MONTHS[m.group(1).lower()], int(m.group(2)))


def _b_iso(m):
    return _ymd(m.group(1), int(m.group(2)), int(m.group(3)))


def _b_numeric(m):
    if m.group(1):
        return _ymd(m.group(3), int(m.group(2)), int(m.group(1)))
    return _ymd(m.group(6), int(m.group(5)), int(m.group(4)))


def _b_relative(m):
    return {"offset_days": {"day after tomorrow": 2, "tomorrow": 1, "today": 0, "tonight": 0, "yesterday": -1}[m.group(1).lower()]}


def _b_in_n(m):
    word = m.group(1).lower()
    n = _NUMWORDS[word] if word in _NUMWORDS else int(word)
    return {"offset_days": n * (7 if m.group(2).lower().startswith("week") else 1)}


def _b_part_of_day(m):
    hour = {"morning": 9, "afternoon": 14, "evening": 18, "night": 21}[m.group(2).lower()]
    offset = {"this": 0, "tomorrow": 1, "yesterday": -1}[m.group(1).lower()]
    return {"hour": hour, "minute": 0, "offset_days": offset, "approx": True}


def _b_end_of(m):
    unit = (m.group(1) or "week").lower()
    return {"relative": f"end_of_{unit}", "approx": True}


def _b_next(m):
    return {"relative": f"next_{m.group(1).lower()}", "approx": True}


def _b_ampm(m):
    h, mi = int(m.group(1)), int(m.group(2) or 0)
    if not (1 <= h <= 12 and mi < 60):
        return None
    return {"hour": h % 12 + (12 if m.group(3).lower() == "p" else 0), "minute": mi}


def _b_range(m):
    h1, m1, h2, m2 = int(m.group(1)), int(m.group(2) or 0), int(m.group(3)), int(m.group(4) or 0)
    if not (1 <= h1 <= 12 and 1 <= h2 <= 12 and m1 < 60 and m2 < 60):
        return None
    pm = 12 if m.group(5).lower() == "p" else 0
    start, end = h1 % 12 + pm, h2 % 12 + pm
    if start > end:                                   # '11-1 pm' means 11 am to 1 pm
        start -= 12
    return {"hour": start, "minute": m1, "end_hour": end, "end_minute": m2}


def _b_24h(m):
    return {"hour": int(m.group(1)), "minute": int(m.group(2))}


def _b_noon(m):
    return {"hour": 12 if m.group(1).lower() == "noon" else 0, "minute": 0}


def _b_eod(m):
    return {"hour": 23, "minute": 59}


_RULES = [  # (name, pattern, kind, builder)
    ("weekday", P_WEEKDAY, "date", _b_weekday), ("day_month", P_DAY_MONTH, "date", _b_day_month),
    ("month_day", P_MONTH_DAY, "date", _b_month_day), ("iso", P_ISO, "date", _b_iso),
    ("numeric", P_NUMERIC, "date", _b_numeric), ("relative", P_RELATIVE, "date", _b_relative),
    ("in_n", P_IN_N, "date", _b_in_n), ("end_of", P_END_OF, "date", _b_end_of),
    ("next_period", P_NEXT, "date", _b_next), ("part_of_day", P_PART_OF_DAY, "time", _b_part_of_day),
    ("range", P_RANGE, "time", _b_range),
    ("ampm", P_AMPM, "time", _b_ampm), ("24h", P_24H, "time", _b_24h),
    ("noon", P_NOON, "time", _b_noon), ("eod", P_EOD, "time", _b_eod),
]


def _drop_overlaps(ms):
    ms = sorted(ms, key=lambda x: (x.start, -(x.end - x.start)))
    out, last_end = [], -1
    for m in ms:
        if m.start >= last_end:
            out.append(m)
            last_end = m.end
    return out


_GAP = re.compile(r"^[\s,]*(?:the\s+)?$", _F)
_GAP_DOT = re.compile(r"^\.[\s,]*$")                 # only after a short weekday like 'Tues.'/'Wed.'


def _merge_adjacent_dates(text, ms):
    """'Monday, Jan 6' is ONE date, not two."""
    out = []
    for m in ms:
        gap_ok = False
        if out and out[-1].kind == "date" and m.kind == "date":
            gap = text[out[-1].end:m.start]
            gap_ok = bool(_GAP.match(gap)) or (bool(_GAP_DOT.match(gap)) and "weekday" in out[-1].parts
                                               and len(out[-1].text) <= 5)
        if gap_ok:
            a, b = out[-1], m
            if ("weekday" in a.parts) != ("weekday" in b.parts):
                explicit = b if "weekday" in a.parts else a
                merged = text[a.start:b.end].rstrip(".,")
                out[-1] = Mention("date", merged, a.start, a.start + len(merged), "weekday+date", dict(explicit.parts))
                continue
        out.append(m)
    return out


def extract_mentions(text: str) -> list[Mention]:
    found = []
    for rule, pattern, kind, builder in _RULES:
        for m in pattern.finditer(text):
            parts = builder(m)
            if parts is None:
                continue
            shown = text[m.start():m.end()].rstrip(".,")
            found.append(Mention(kind, shown, m.start(), m.start() + len(shown), rule, parts))
    return _merge_adjacent_dates(text, _drop_overlaps(found))


# ---------- resolving mentions to real dates and times ----------
def resolve_date(m: Mention, base: date):
    p = m.parts
    if m.kind != "date":
        return None
    if "offset_days" in p:
        return base + timedelta(days=p["offset_days"])
    rel = p.get("relative")
    if rel:
        first_of_next = date(base.year + (base.month == 12), base.month % 12 + 1, 1)
        return {"end_of_week": base + timedelta(days=(4 - base.weekday()) % 7),
                "end_of_month": first_of_next - timedelta(days=1),
                "next_week": base + timedelta(days=7 - base.weekday()),
                "next_month": first_of_next}[rel]
    if "month" in p:
        try:
            if p["year"]:
                return date(p["year"], p["month"], p["day"])
            cand = date(base.year, p["month"], p["day"])
        except ValueError:
            return None
        return date(base.year + 1, p["month"], p["day"]) if (base - cand).days > 14 else cand
    start = base + timedelta(days=7 - base.weekday()) if p.get("modifier") == "next" else base
    return start + timedelta(days=(p["weekday"] - start.weekday()) % 7)


def resolve_time(m: Mention):
    return time(m.parts["hour"], m.parts["minute"]) if m.kind == "time" else None


def best_datetime(mentions, base: date) -> dict:
    """The first date that resolves, and the first time of day. Both may be None.
    'approx' tells the caller the phrase was vague ('end of the week', 'this morning')."""
    d = next(((m, resolve_date(m, base)) for m in mentions if m.kind == "date" and resolve_date(m, base)), None)
    t = next(((m, resolve_time(m)) for m in mentions if m.kind == "time"), None)
    date_val = date_text = None
    date_approx = False
    if d:
        date_val, date_text, date_approx = d[1], d[0].text, bool(d[0].parts.get("approx"))
    elif t and "offset_days" in t[0].parts:                     # 'tomorrow evening' carries its own day
        date_val, date_text = base + timedelta(days=t[0].parts["offset_days"]), t[0].text
    return {"date": date_val.isoformat() if date_val else None, "date_text": date_text, "date_approx": date_approx,
            "time": t[1].strftime("%H:%M") if t else None, "time_text": t[0].text if t else None,
            "time_approx": bool(t and t[0].parts.get("approx"))}


# ---------- links ----------
MEETING_HOSTS = ("meet.google.com", "zoom.us", "teams.microsoft.com", "teams.live.com", "webex.com",
                 "whereby.com", "meet.jit.si")
FORM_HOSTS = ("forms.gle", "forms.office.com", "typeform.com", "tally.so", "surveymonkey.com", "jotform.com")


def classify_link(url: str) -> str:
    u = url.lower()
    if "docs.google.com/forms" in u or any(h in u for h in FORM_HOSTS):
        return "form"
    if any(h in u for h in MEETING_HOSTS):
        return "meeting"
    return "other"


def find_links(text: str) -> dict:
    out = {"meeting": [], "form": [], "other": []}
    for m in P_URL.finditer(text):
        url = m.group(0).rstrip(".,;:!?")
        if url.endswith(")") and "(" not in url:
            url = url[:-1]
        if url not in out[classify_link(url)]:
            out[classify_link(url)].append(url)
    return out
