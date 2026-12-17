"""Synthetic email generator. FOR TESTING THE PIPELINE ONLY.

Templated text is far easier than real email, so scores on this data are NOT
resume claims. Real numbers come from YOUR labelled inbox (data/real/).
Hard cases are included on purpose: FYI emails that mention dates, promos with
'ends Friday', and messages that need two labels at once.
"""
import argparse
import csv
import random
from datetime import datetime, timedelta
from pathlib import Path

from src.common.schema import COLUMNS

NAMES = ["Priya", "Rahul", "Ananya", "Vikram", "Sneha", "Arjun", "Meera", "Kabir", "Isha", "Rohan"]
TOPICS = ["project review", "placement prep", "club event", "lab submission", "hackathon",
          "internship onboarding", "research seminar", "workshop"]
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
TIMES = ["10 am", "11:30 am", "2 pm", "4:15 pm", "6 pm"]
LINKS = ["https://forms.example.com/a1", "https://forms.example.com/b2", "https://forms.example.com/c3"]
DISTRACTORS = ["Also, the cafeteria menu changed this week.", "Parking near block C is limited.",
               "Sent from my phone.", "Please ignore any earlier duplicate message."]

TEMPLATES = {
    "meeting": [
        "Can we meet on {d} at {t} to discuss the {topic}?",
        "Inviting you to a call about the {topic} on {d} at {t}.",
        "Let's sync {d} {t} regarding the {topic}. I'll share the meet link.",
    ],
    "deadline_form": [
        "Please submit the {topic} form by {d} EOD: {link}",
        "Registration for the {topic} closes {d}. Fill this form: {link}",
        "Reminder: {topic} documents are due {d}. Upload here: {link}",
    ],
    "reply_needed": [
        "Could you confirm whether you can take up the {topic} task?",
        "Please let me know your availability for the {topic}.",
        "{n}, can you share your feedback on the {topic} draft?",
    ],
    "fyi": [
        "Sharing the slides from the {topic} session held on {d}. No action needed.",
        "Notes from the {topic} are attached for your reference.",
        "Great turnout at the {topic} on {d}. Thanks everyone!",
        "Newsletter: this week's highlights on {topic}. Early bird offer ends {d}.",
        "Your {topic} ticket is confirmed. See you there.",
    ],
}

LABEL_SETS = [
    (["meeting"], 0.22), (["deadline_form"], 0.22), (["reply_needed"], 0.18), (["fyi"], 0.28),
    (["meeting", "deadline_form"], 0.04), (["meeting", "reply_needed"], 0.03),
    (["deadline_form", "reply_needed"], 0.03),
]


def make_body(labels, topic, rng, noise):
    slots = dict(n=rng.choice(NAMES), d=rng.choice(DAYS), t=rng.choice(TIMES),
                 link=rng.choice(LINKS), topic=topic)
    parts = [rng.choice(TEMPLATES[lab]).format(**slots) for lab in labels]
    if rng.random() < noise:
        parts.append(rng.choice(DISTRACTORS))
    body = f"Hi, {' '.join(parts)} Thanks, {rng.choice(NAMES)}"
    if rng.random() < noise:  # messy real-world style
        body = "".join(ch for ch in body.lower() if ch.isalnum() or ch in " :/.")
    return body


def generate(n_threads: int, seed: int, noise: float):
    rng = random.Random(seed)
    start = datetime(2025, 1, 6, 9, 0)
    rows, counter = [], 0
    sets, weights = zip(*LABEL_SETS)
    for i in range(n_threads):
        topic = rng.choice(TOPICS)
        sender = f"{rng.choice(NAMES).lower()}@example.edu"
        t0 = start + timedelta(days=rng.randint(0, 700), hours=rng.randint(0, 8))
        for k in range(rng.choice([1, 1, 2, 3])):
            labels = rng.choices(sets, weights)[0]
            counter += 1
            rows.append({
                "email_id": f"e{counter:05d}", "thread_id": f"t{i:04d}",
                "timestamp": (t0 + timedelta(hours=5 * k)).isoformat(),
                "sender": sender, "subject": ("Re: " if k else "") + topic.title(),
                "body": make_body(labels, topic, rng, noise), "labels": "|".join(labels),
            })
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-threads", type=int, default=800)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--noise", type=float, default=0.3)
    ap.add_argument("--out", default="data/synthetic/emails.csv")
    a = ap.parse_args()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    rows = generate(a.n_threads, a.seed, a.noise)
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {len(rows)} emails in {a.n_threads} threads -> {a.out}")
