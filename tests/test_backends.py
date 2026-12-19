from src.approval.backends import FileBackend, build_ics, esc

EVENT = {"uid": "abc123@email-agent", "title": "Review, plan; v2", "date": "2030-01-09", "time": "16:00",
         "link": "https://meet.google.com/abc-defg"}


def read(tmp_path, name="abc123.ics"):
    return (tmp_path / "calendar" / name).read_bytes().decode("utf-8")      # raw bytes keep the CRLF line endings


def test_event_file_has_the_important_fields(tmp_path):
    FileBackend(tmp_path).apply("calendar_event", "create", EVENT)
    text = read(tmp_path)
    for needle in ("UID:abc123@email-agent", "DTSTART:20300109T160000", "DTEND:20300109T170000", "SEQUENCE:0",
                   "SUMMARY:Review\\, plan\\; v2", "STATUS:CONFIRMED", "URL:https://meet.google.com/abc-defg"):
        assert needle in text, needle
    assert text.startswith("BEGIN:VCALENDAR\r\n") and text.endswith("END:VCALENDAR\r\n")


def test_update_keeps_the_uid_and_raises_the_sequence(tmp_path):
    b = FileBackend(tmp_path)
    b.apply("calendar_event", "create", EVENT)
    b.apply("calendar_event", "update", {**EVENT, "date": "2030-01-10"})
    text = read(tmp_path)
    assert "UID:abc123@email-agent" in text and "SEQUENCE:1" in text and "DTSTART:20300110T160000" in text
    assert len(list((tmp_path / "calendar").glob("*.ics"))) == 1


def test_retried_create_does_not_bump_the_version(tmp_path):
    b = FileBackend(tmp_path)
    b.apply("calendar_event", "create", EVENT)
    b.apply("calendar_event", "create", EVENT)
    assert "SEQUENCE:0" in read(tmp_path)


def test_cancel(tmp_path):
    b = FileBackend(tmp_path)
    b.apply("calendar_event", "create", EVENT)
    b.apply("calendar_event", "cancel", EVENT)
    text = read(tmp_path)
    assert "METHOD:CANCEL" in text and "STATUS:CANCELLED" in text and "SEQUENCE:1" in text


def test_all_day_event_and_task(tmp_path):
    b = FileBackend(tmp_path)
    b.apply("calendar_event", "create", {**EVENT, "time": None})
    assert "DTSTART;VALUE=DATE:20300109" in read(tmp_path) and "DTEND;VALUE=DATE:20300110" in read(tmp_path)
    b.apply("task", "create", {"uid": "t1@email-agent", "title": "Fill form", "due_date": "2030-01-12", "due_time": None})
    text = read(tmp_path, "t1.ics")
    assert "BEGIN:VTODO" in text and "DUE;VALUE=DATE:20300112" in text and "STATUS:NEEDS-ACTION" in text


def test_reply_draft_is_saved_as_text(tmp_path):
    out = FileBackend(tmp_path).apply("reply_draft", "create", {"uid": "d1@email-agent", "to": "a@x.com",
                                                                 "subject": "Re: Hi", "draft": "Thanks!"})
    assert "Thanks!" in open(out["path"], encoding="utf-8").read()


def test_long_lines_are_folded_and_text_is_escaped():
    text = build_ics("calendar_event", "create", {**EVENT, "title": "é" * 200}, 0)
    assert max(len(line.encode("utf-8")) for line in text.split("\r\n")) <= 75
    assert esc("a,b;c\nd\\") == "a\\,b\\;c\\nd\\\\"
