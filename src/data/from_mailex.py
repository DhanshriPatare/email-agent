"""Convert MailEx JSON threads into our CSV format with our 4 labels.

    python -m src.data.from_mailex data/public/mailex/data
    python -m src.data.from_mailex data/public/mailex/data --extra-train full_data   # optional more training data

Writes data/public/mailex_train.csv, mailex_dev.csv, mailex_test.csv

Mapping (MailEx event -> our label). It is APPROXIMATE - say so in your README:
  any '*Meeting*' event                      -> meeting
  any 'Request_*' event                      -> reply_needed   (someone asks you for something)
  an action with a date or time argument     -> deadline_form  (proxy: Enron has almost no web forms)
  none of the above (incl. 'O' = no event)   -> fyi
"""
import argparse
import csv
import glob
import json
import re
from collections import Counter
from pathlib import Path

from src.common.schema import COLUMNS, LABELS

DEADLINE_ARGS = {"Action Date", "Action Time"}


def labels_for_turn(turn_events: dict) -> list[str]:
    types, args = set(), set()
    for etype, body in turn_events.items():
        if etype == "O":
            continue
        types.add(etype)
        for seq in body.get("labels", []):
            for tag in seq:
                if ":B-" in tag:
                    args.add(tag.split(":B-")[1])
    out = set()
    if any("Meeting" in t for t in types):
        out.add("meeting")
    if any(t.startswith("Request_") for t in types):
        out.add("reply_needed")
    if args & DEADLINE_ARGS:
        out.add("deadline_form")
    if not out:
        out.add("fyi")
    return sorted(out, key=LABELS.index)


def flatten(x):
    """MailEx stores an email as a list of sentences, each a list of words. Accept any nesting."""
    if isinstance(x, str):
        yield x
    else:
        for item in x:
            yield from flatten(item)


def detok(tokens) -> str:
    return re.sub(r"\s+([,.;:!?)\]])", r"\1", " ".join(flatten(tokens))).strip()


def thread_rows(path: str) -> list[dict]:
    d = json.load(open(path, encoding="utf-8"))
    stem = Path(path).stem
    # event keys look like 'turn_0'; accept 0- or 1-based numbering
    idx = {int(re.findall(r"\d+", k)[-1]): v for k, v in d["events"].items() if re.findall(r"\d+", k)}
    offset = 0 if (not idx or 0 in idx) else min(idx)
    return [{
        "email_id": f"{stem}_{i}", "thread_id": stem, "timestamp": "2000-01-01T00:00:00",
        "sender": "", "subject": "", "body": detok(tokens),
        "labels": "|".join(labels_for_turn(idx.get(i + offset, {}))),
    } for i, tokens in enumerate(d["sentences"])]


def convert_all(root: str, extra_train=()):
    files = {s: sorted(glob.glob(f"{root}/{s}/*.json")) for s in ("train", "dev", "test")}
    held_out = {Path(p).name for s in ("dev", "test") for p in files[s]}
    seen = {Path(p).name for p in files["train"]}
    skipped = 0
    for folder in extra_train:                      # leak guard: never train on a dev/test thread
        for p in sorted(glob.glob(f"{root}/{folder}/*.json")):
            name = Path(p).name
            if name in held_out or name in seen:
                skipped += 1
                continue
            files["train"].append(p)
            seen.add(name)
    rows = {s: [r for p in files[s] for r in thread_rows(p)] for s in files}
    return rows, skipped


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root", help="e.g. data/public/mailex/data")
    ap.add_argument("--extra-train", nargs="*", default=[], help="extra folders of threads to add to TRAIN")
    ap.add_argument("--out-dir", default="data/public")
    a = ap.parse_args()
    rows, skipped = convert_all(a.root, a.extra_train)
    Path(a.out_dir).mkdir(parents=True, exist_ok=True)
    for split, rs in rows.items():
        out = f"{a.out_dir}/mailex_{split}.csv"
        with open(out, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=COLUMNS, lineterminator="\n")
            w.writeheader()
            w.writerows(rs)
        c = Counter(l for r in rs for l in r["labels"].split("|"))
        print(f"{split:<6}{len(rs):>5} emails  " + "  ".join(f"{n}={c.get(n, 0)}" for n in LABELS) + f"  -> {out}")
    train_labels = Counter(l for r in rows["train"] for l in r["labels"].split("|"))
    if rows["train"] and train_labels["fyi"] / len(rows["train"]) > 0.9:
        print("WARNING: >90% of train emails are 'fyi' - the event-to-label mapping may not match the files.")
    if skipped:
        print(f"(skipped {skipped} extra-train threads already in train or in dev/test)")