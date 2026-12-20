from datetime import datetime

from src.extract.pipeline import extract_fields

RECEIVED = datetime(2025, 1, 6, 9, 0)


def test_meeting_email_is_fully_resolved():
    out = extract_fields("Review", "Can we meet Thursday at 4 pm? Zoom: https://zoom.us/j/123", RECEIVED, ["meeting"])
    assert out["when"]["date"] == "2025-01-09" and out["when"]["time"] == "16:00"
    assert out["links"]["meeting"] == ["https://zoom.us/j/123"] and not out["needs_review"]


def test_deadline_email_with_form_link():
    out = extract_fields("Registration", "Fill the form by 12 Jan: https://forms.gle/abc", RECEIVED, ["deadline_form"])
    assert out["when"]["date"] == "2025-01-12" and out["links"]["form"] == ["https://forms.gle/abc"]


def test_missing_date_goes_to_review():
    out = extract_fields("Quick sync", "Let's meet soon about the project", RECEIVED, ["meeting"])
    assert out["needs_review"] and "no date" in out["review_reasons"][0]


def test_conflicting_dates_go_to_review():
    out = extract_fields("Plan", "Meet Tuesday. Actually Wednesday works too.", RECEIVED, ["meeting"])
    assert out["needs_review"] and any("several" in r for r in out["review_reasons"])


def test_fyi_without_dates_needs_no_review():
    assert not extract_fields("Digest", "Highlights of the week.", RECEIVED, ["fyi"])["needs_review"]


def test_approximate_phrases_are_flagged_for_review():
    out = extract_fields("Report", "Please send it by the end of the week", RECEIVED, ["deadline_form"])
    assert out["when"]["date"] == "2025-01-10" and out["needs_review"]
    assert any("approximate" in r for r in out["review_reasons"])
    out = extract_fields("Sync", "Can we talk this morning?", RECEIVED, ["meeting"])
    assert out["when"]["time"] == "09:00" and out["when"]["time_approx"] and out["needs_review"]
