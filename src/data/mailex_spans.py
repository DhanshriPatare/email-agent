"""Read the gold date/time spans that MailEx annotators marked inside each email.

MailEx tags words like 'Request_Meeting:B-Meeting Date'. Any argument whose name ends in Date or Time
(Meeting Date, Action Date, Meeting Time, Action Time...) is a gold span for evaluating extraction.

The file layout is not fully documented, so alignment is checked, not assumed: a tag sequence is used
only if its length matches the words it labels. Anything that cannot be aligned is COUNTED and reported.
"""
from __future__ import annotations

import glob
import json
import re
from pathlib import Path

from src.data.from_mailex import detok, flatten


def kind_of(arg: str):
    return "date" if arg.endswith("Date") else "time" if arg.endswith("Time") else None


def sentences_of(turn) -> list[list[str]]:
    """One email -> list of sentences, each a list of words (accepts flat or nested input)."""
    if turn and all(isinstance(t, str) for t in turn):
        return [list(turn)]
    return [list(flatten(s)) for s in turn]


def align(sents, seqs):
    """Pair each tag sequence with the words it labels; None if the layout is not understood."""
    flat = [w for s in sents for w in s]
    if len(seqs) == len(sents) and all(len(q) == len(s) for q, s in zip(seqs, sents)):
        return list(zip(sents, seqs))
    if seqs and all(len(q) == len(flat) for q in seqs):
        return [(flat, q) for q in seqs]
    return None


def spans_from_tags(tokens, tags):
    spans, cur = [], None
    for tok, tag in zip(tokens, tags):
        bio_arg = tag.split(":", 1)[1] if ":" in tag else ""
        if "-" in bio_arg:
            bio, arg = bio_arg.split("-", 1)
            if bio == "B" or cur is None or cur[0] != arg:
                if cur:
                    spans.append(cur)
                cur = [arg, [tok]]
            else:
                cur[1].append(tok)
        else:
            if cur:
                spans.append(cur)
            cur = None
    if cur:
        spans.append(cur)
    return [(arg, " ".join(words)) for arg, words in spans]


def _has_date_time_tag(seqs) -> bool:
    return any(re.search(r":[BI]-[^|]*(Date|Time)$", t) for q in seqs for t in q)


def thread_gold(path: str):
    """-> (emails, stats). Each email: {'email_id','thread_id','text','gold': [(kind, text), ...]}."""
    d = json.load(open(path, encoding="utf-8"))
    stem = Path(path).stem
    idx = {int(re.findall(r"\d+", k)[-1]): v for k, v in d["events"].items() if re.findall(r"\d+", k)}
    offset = 0 if (not idx or 0 in idx) else min(idx)
    emails, stats = [], {"event_groups_with_dates": 0, "aligned": 0, "unaligned": 0}
    for i, turn in enumerate(d["sentences"]):
        sents, gold = sentences_of(turn), {}
        for body in idx.get(i + offset, {}).values():
            seqs = body.get("labels", [])
            if not _has_date_time_tag(seqs):
                continue
            stats["event_groups_with_dates"] += 1
            pairs = align(sents, seqs)
            if pairs is None:
                stats["unaligned"] += 1
                continue
            stats["aligned"] += 1
            for toks, tags in pairs:
                for arg, text in spans_from_tags(toks, tags):
                    kind = kind_of(arg)
                    if kind:
                        gold[(kind, " ".join(re.findall(r"[a-z0-9]+", text.lower())))] = (kind, text)
        emails.append({"email_id": f"{stem}_{i}", "thread_id": stem, "text": detok(sents), "gold": list(gold.values())})
    return emails, stats


def load_split(root: str, split: str):
    emails, total = [], {"event_groups_with_dates": 0, "aligned": 0, "unaligned": 0}
    for p in sorted(glob.glob(f"{root}/{split}/*.json")):
        e, s = thread_gold(p)
        emails += e
        for k in total:
            total[k] += s[k]
    return emails, total
