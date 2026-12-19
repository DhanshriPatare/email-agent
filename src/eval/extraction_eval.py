"""Score date/time extraction against the spans MailEx annotators marked.

    python -m src.eval.extraction_eval --split dev --show-errors 10     # develop and fix rules on DEV
    python -m src.eval.extraction_eval --split test                     # final number: run on TEST once

A predicted mention counts as correct when it shares at least half the words of a gold span
(one-to-one matching). Precision is a LOWER BOUND: MailEx only marks dates that are event arguments,
so a real date elsewhere in the email is counted as a false positive.
Install `dateparser` to also score it as a comparison baseline.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from src.data.mailex_spans import load_split
from src.extract.rules import extract_mentions

KINDS = ("date", "time")


def toks(s: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", s.lower())


def overlap(a, b) -> float:
    sa, sb = set(a), set(b)
    return len(sa & sb) / min(len(sa), len(sb)) if sa and sb else 0.0


def match_counts(gold, pred, thr=0.5):
    """gold, pred: lists of token lists. Returns (tp, fp, fn) with one-to-one greedy matching."""
    used, tp = set(), 0
    for g in gold:
        best, bi = 0.0, None
        for i, p in enumerate(pred):
            o = overlap(g, p) if i not in used else 0.0
            if o > best:
                best, bi = o, i
        if best >= thr:
            used.add(bi)
            tp += 1
    return tp, len(pred) - tp, len(gold) - tp


def rules_extract(text):
    return [(m.kind, m.text) for m in extract_mentions(text)]


def dateparser_extract(text):
    import dateparser.search
    found = dateparser.search.search_dates(text, languages=["en"],
                                           settings={"PREFER_DATES_FROM": "future", "DATE_ORDER": "DMY"}) or []
    return [("time" if re.search(r"\d\s*[ap]\.?m|\d:\d\d|noon|midnight", s, re.I) else "date", s) for s, _ in found]


def evaluate_extractor(emails, extract, show_errors=0):
    per_thread = defaultdict(lambda: np.zeros((len(KINDS), 3)))      # thread -> [kind][tp, fp, fn]
    misses, extras = [], []
    for e in emails:
        pred = extract(e["text"])
        for k, kind in enumerate(KINDS):
            g = [(t, toks(t)) for kk, t in e["gold"] if kk == kind]
            p = [(t, toks(t)) for kk, t in pred if kk == kind]
            tp, fp, fn = match_counts([x[1] for x in g], [x[1] for x in p])
            per_thread[e["thread_id"]][k] += (tp, fp, fn)
            if show_errors and fn:
                misses += [(kind, t) for t, tk in g if not any(overlap(tk, pk) >= 0.5 for _, pk in p)]
            if show_errors and fp:
                extras += [(kind, t) for t, tk in p if not any(overlap(tk, gk) >= 0.5 for _, gk in g)]
    return per_thread, misses, extras


def prf(c):
    tp, fp, fn = c
    p, r = (tp / (tp + fp) if tp + fp else 0.0), (tp / (tp + fn) if tp + fn else 0.0)
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def summarize(per_thread, n_boot=1000, seed=0):
    ids = list(per_thread)
    arr = np.stack([per_thread[i] for i in ids])                      # threads x kinds x 3
    rng = np.random.default_rng(seed)
    rows = {}
    for k, kind in enumerate(KINDS):
        p, r, f = prf(arr[:, k].sum(axis=0))
        boots = [prf(arr[rng.integers(0, len(ids), len(ids)), k].sum(axis=0))[2] for _ in range(n_boot)]
        rows[kind] = {"precision": p, "recall": r, "f1": f, "ci": [float(np.percentile(boots, 2.5)),
                      float(np.percentile(boots, 97.5))], "gold": int(arr[:, k, 0].sum() + arr[:, k, 2].sum())}
    return rows


def main(root, split, out, show_errors):
    emails, stats = load_split(root, split)
    gold_n = sum(len(e["gold"]) for e in emails)
    print(f"\nsplit: {split}   emails: {len(emails)}   gold date/time spans: {gold_n}")
    print(f"event groups with date/time tags: {stats['event_groups_with_dates']}  "
          f"(aligned {stats['aligned']}, could not align {stats['unaligned']})")
    if gold_n == 0:
        raise SystemExit("No gold spans found. Run with --debug to inspect the file layout.")

    extractors = {"rules": rules_extract}
    try:
        import dateparser  # noqa: F401
        extractors["dateparser"] = dateparser_extract
    except ImportError:
        print("(dateparser not installed - skipping that comparison)")

    results, rule_errors = {}, ([], [])
    for name, fn in extractors.items():
        per_thread, misses, extras = evaluate_extractor(emails, fn, show_errors if name == "rules" else 0)
        results[name] = summarize(per_thread)
        if name == "rules":
            rule_errors = (misses, extras)

    print(f"\n{'extractor':<12}{'kind':<6}{'precision':>10}{'recall':>8}{'F1':>7}   {'95% CI':<13}{'gold':>5}")
    for name, rows in results.items():
        for kind, r in rows.items():
            print(f"{name:<12}{kind:<6}{r['precision']:>10.3f}{r['recall']:>8.3f}{r['f1']:>7.3f}   "
                  f"{r['ci'][0]:.3f}-{r['ci'][1]:.3f}{r['gold']:>7}")
    if show_errors:
        for title, items in (("MISSED (in gold, not found)", rule_errors[0]), ("EXTRA (found, not in gold)", rule_errors[1])):
            print(f"\n{title} - first {show_errors}:")
            for kind, t in items[:show_errors]:
                print(f"  [{kind}] {t!r}")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps({"split": split, "results": results}, indent=2))


def debug(root, split):
    import glob
    for p in sorted(glob.glob(f"{root}/{split}/*.json"))[:40]:
        d = json.load(open(p, encoding="utf-8"))
        for key, turn in d["events"].items():
            for etype, body in turn.items():
                if any("Date" in t or "Time" in t for q in body.get("labels", []) for t in q):
                    i = int(re.findall(r"\d+", key)[-1])
                    print(f"file {Path(p).name}  event key {key!r}  type {etype}")
                    print("  number of sentences in this email:", len(d["sentences"][min(i, len(d['sentences']) - 1)]))
                    print("  tag sequences:", len(body["labels"]), "lengths:", [len(q) for q in body["labels"]])
                    print("  words per sentence:", [len(s) if isinstance(s, list) else 1
                                                  for s in d["sentences"][min(i, len(d['sentences']) - 1)]])
                    print("  first sequence:", body["labels"][0][:25])
                    return


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/public/mailex/data")
    ap.add_argument("--split", default="dev", choices=["train", "dev", "test"])
    ap.add_argument("--out", default="reports/extraction.json")
    ap.add_argument("--show-errors", type=int, default=0)
    ap.add_argument("--debug", action="store_true")
    a = ap.parse_args()
    debug(a.root, a.split) if a.debug else main(a.root, a.split, a.out, a.show_errors)
