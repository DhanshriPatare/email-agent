"""Single source of truth for labels and the dataset format."""

# Multi-label: one email can need more than one thing from you.
LABELS = ["meeting", "deadline_form", "reply_needed", "fyi"]

# Columns of every emails CSV (synthetic or real).
COLUMNS = ["email_id", "thread_id", "timestamp", "sender", "subject", "body", "labels"]


def parse_labels(cell: str) -> list[str]:
    """'meeting|reply_needed' -> ['meeting', 'reply_needed']"""
    labels = [x for x in str(cell).split("|") if x]
    unknown = [x for x in labels if x not in LABELS]
    if unknown:
        raise ValueError(f"Unknown labels: {unknown}")
    return labels


def to_multihot(labels: list[str]) -> list[int]:
    return [1 if name in labels else 0 for name in LABELS]
