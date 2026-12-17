"""Label your emails in the terminal. Progress is saved after every email, so you can quit and resume.

    python -m src.data.label_tool                       # random order
    python -m src.data.label_tool --contains "invit|meeting|calendar"   # target a rare label

Keys: m=meeting  d=deadline_form  r=reply_needed  f=fyi   (combine: 'md' = meeting + deadline_form)
      s=skip   u=undo last   q=quit
"""
import argparse
import csv
import re
from collections import Counter
from pathlib import Path

import pandas as pd

from src.common.schema import COLUMNS, LABELS, parse_labels

KEYS = {"m": "meeting", "d": "deadline_form", "r": "reply_needed", "f": "fyi"}


def parse_choice(text: str):
    """'md' -> ['meeting', 'deadline_form']; invalid or empty -> None."""
    text = text.strip().lower()
    if not text or any(c not in KEYS for c in text):
        return None
    return sorted({KEYS[c] for c in text}, key=LABELS.index)


def save(rows, path):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def counts(rows):
    c = Counter(l for r in rows for l in parse_labels(r["labels"]))
    return "  ".join(f"{name}={c.get(name, 0)}" for name in LABELS) + f"   total={len(rows)}"


def main(raw, out, contains, seed):
    df = pd.read_csv(raw, dtype=str).fillna("")
    done = pd.read_csv(out, dtype=str).fillna("").to_dict("records") if Path(out).exists() else []
    seen = {r["email_id"] for r in done}
    todo = df[~df["email_id"].isin(seen)]
    if contains:
        pat = re.compile(contains, re.I)
        todo = todo[todo.apply(lambda r: bool(pat.search(r["subject"] + " " + r["body"])), axis=1)]
    todo = todo.sample(frac=1, random_state=seed).to_dict("records")
    print(f"{len(todo)} emails to label.  So far: {counts(done)}")
    print(__doc__.split("Keys:")[1].strip(), "\n")

    pos_of, i = {}, 0
    while i < len(todo):
        row = todo[i]
        print("-" * 70)
        print(f"From: {row['sender']}\nDate: {row['timestamp']}\nSubject: {row['subject']}\n")
        print(row["body"][:900], "\n")
        while True:
            ans = input("labels> ").strip().lower()
            if ans == "q":
                save(done, out)
                print("Saved.", counts(done))
                return
            if ans == "s":
                i += 1
                break
            if ans == "u":
                if done and done[-1]["email_id"] in pos_of:
                    gone = done.pop()
                    save(done, out)
                    i = pos_of[gone["email_id"]]          # go back and show that email again
                    print(f"Undid {gone['email_id']}.", counts(done))
                    break
                print("Nothing to undo.")
                continue
            labels = parse_choice(ans)
            if labels is None:
                print("Use m / d / r / f (combine like 'md'), s, u or q.")
                continue
            done.append({**{c: row[c] for c in COLUMNS if c != "labels"}, "labels": "|".join(labels)})
            pos_of[row["email_id"]] = i
            save(done, out)
            print("  ->", "+".join(labels), "|", counts(done))
            i += 1
            break
    save(done, out)
    print("All done.", counts(done))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/real/emails_raw.csv")
    ap.add_argument("--out", default="data/real/emails.csv")
    ap.add_argument("--contains", help="regex: only show emails matching it (for rare labels)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    main(a.raw, a.out, a.contains, a.seed)
