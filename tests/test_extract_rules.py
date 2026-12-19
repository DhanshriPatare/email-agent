from datetime import date, time

from src.extract.rules import (best_datetime, classify_link, extract_mentions, find_links, resolve_date,
                               resolve_time)

MON = date(2025, 1, 6)          # a Monday


def one(text, kind):
    return [m for m in extract_mentions(text) if m.kind == kind]


def test_weekday_and_time():
    d, t = one("Meet Thursday at 4 pm", "date")[0], one("Meet Thursday at 4 pm", "time")[0]
    assert resolve_date(d, MON) == date(2025, 1, 9) and resolve_time(t) == time(16, 0)


def test_next_weekday_is_in_the_following_week():
    assert resolve_date(one("next Friday", "date")[0], MON) == date(2025, 1, 17)
    assert resolve_date(one("this Friday", "date")[0], MON) == date(2025, 1, 10)


def test_weekday_plus_date_is_one_mention():
    ms = one("Monday, Jan 6 works", "date")
    assert len(ms) == 1 and ms[0].text == "Monday, Jan 6" and resolve_date(ms[0], MON) == date(2025, 1, 6)


def test_formats_of_dates():
    assert resolve_date(one("due 12 Jan 2025", "date")[0], MON) == date(2025, 1, 12)
    assert resolve_date(one("due 12th of January", "date")[0], MON) == date(2025, 1, 12)
    assert resolve_date(one("on 06/02/2025", "date")[0], MON) == date(2025, 2, 6)       # day first
    assert resolve_date(one("on 2025-03-04", "date")[0], MON) == date(2025, 3, 4)
    assert resolve_date(one("by Jan 15", "date")[0], MON) == date(2025, 1, 15)


def test_year_rolls_over_when_date_is_clearly_past():
    assert resolve_date(one("Feb 1", "date")[0], date(2025, 12, 20)) == date(2026, 2, 1)


def test_relative_dates():
    assert resolve_date(one("tomorrow", "date")[0], MON) == date(2025, 1, 7)
    assert resolve_date(one("day after tomorrow", "date")[0], MON) == date(2025, 1, 8)
    assert resolve_date(one("in 2 weeks", "date")[0], MON) == date(2025, 1, 20)


def test_times():
    assert resolve_time(one("at 11:30 am", "time")[0]) == time(11, 30)
    assert resolve_time(one("at 12 am", "time")[0]) == time(0, 0)
    assert resolve_time(one("at 16:15", "time")[0]) == time(16, 15)
    assert resolve_time(one("by noon", "time")[0]) == time(12, 0)
    assert resolve_time(one("by EOD", "time")[0]) == time(23, 59)
    r = one("from 2-3 pm", "time")[0]
    assert (r.parts["hour"], r.parts["end_hour"]) == (14, 15)
    assert one("11-1 pm", "time")[0].parts["hour"] == 11


def test_things_that_are_not_dates():
    for text in ["the sun was out", "she sat down", "I may go", "version 3.5 released", "10 amazing things", "ratio 1:1"]:
        assert extract_mentions(text) == [], text


def test_impossible_dates_do_not_resolve():
    assert resolve_date(one("on 31/02/2025", "date")[0], MON) is None
    assert one("on 45 Jan", "date") == []


def test_best_datetime_pairs_first_date_and_time():
    out = best_datetime(extract_mentions("Call on Thursday at 4 pm, or Friday at 5 pm"), MON)
    assert out["date"] == "2025-01-09" and out["time"] == "16:00"


def test_links_are_cleaned_and_classified():
    links = find_links("Join https://meet.google.com/abc-defg. Form (https://forms.gle/xyz), see www.college.edu/x")
    assert links["meeting"] == ["https://meet.google.com/abc-defg"]
    assert links["form"] == ["https://forms.gle/xyz"]
    assert links["other"] == ["www.college.edu/x"]
    assert classify_link("https://docs.google.com/forms/d/e/abc/viewform") == "form"
