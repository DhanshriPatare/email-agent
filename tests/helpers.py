from datetime import datetime

from src.approval.proposals import build_candidates, insert_proposal
from src.extract.pipeline import extract_fields

PROBS = {l: 0.95 for l in ("meeting", "deadline_form", "reply_needed", "fyi")}


def make(conn, i, body, labels=("meeting",), thread="t1", subject="Review", sender="a@x.com"):
    """Feed one fake email through extract -> candidates -> insert. Returns the new proposal ids."""
    email = {"email_id": f"e{i}", "thread_id": thread, "subject": subject, "body": body, "sender": sender}
    fields = extract_fields(subject, body, datetime.now(), labels)
    draft = "Thanks, will do." if "reply_needed" in labels else None
    ids = [insert_proposal(conn, email, c) for c in build_candidates(email, labels, PROBS, fields, draft)]
    return [x for x in ids if x]
