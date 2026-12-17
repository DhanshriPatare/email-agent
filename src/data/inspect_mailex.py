"""Print what is inside the MailEx dataset: event types, argument names, split sizes.

    python -m src.data.inspect_mailex data/public/mailex/data
"""
import glob
import json
import sys
from collections import Counter

root = sys.argv[1]
for split in ("train", "dev", "test"):
    files = sorted(glob.glob(f"{root}/{split}/*.json"))
    types, args = Counter(), Counter()
    emails = event_emails = 0
    for path in files:
        d = json.load(open(path, encoding="utf-8"))
        emails += len(d["sentences"])
        event_emails += len(d["events"])
        for turn in d["events"].values():
            for etype, body in turn.items():
                types[etype] += 1
                for seq in body["labels"]:
                    for tag in seq:
                        if ":B-" in tag:
                            args[tag.split(":B-")[1]] += 1
    print(f"\n=== {split}: {len(files)} threads, {emails} emails, {event_emails} with >=1 event, "
          f"{emails - event_emails} with none ===")
    if split == "train":
        print("Event types:", dict(types.most_common()))
        print("Top argument names:", dict(args.most_common(40)))
