import json

from src.data.mailex_spans import align, spans_from_tags, thread_gold

TAGS = ["O", "Request_Meeting:B-Meeting Date", "Request_Meeting:I-Meeting Date", "O", "Request_Meeting:B-Meeting Time"]


def write(tmp_path, sentences, labels, key="turn_0"):
    d = {"events": {key: {"Request_Meeting": {"labels": labels, "triggers": [""], "extras": [""]}}}, "sentences": sentences}
    p = tmp_path / "t1.json"
    p.write_text(json.dumps(d))
    return str(p)


def test_spans_from_tags():
    assert spans_from_tags(["see", "next", "Friday", "at", "4pm"], TAGS) == [("Meeting Date", "next Friday"), ("Meeting Time", "4pm")]


def test_layout_one_tag_sequence_per_sentence(tmp_path):
    sents = [[["Hello", "."], ["see", "next", "Friday", "at", "4pm"]]]
    emails, stats = thread_gold(write(tmp_path, sents, [["O", "O"], TAGS]))
    assert emails[0]["gold"] == [("date", "next Friday"), ("time", "4pm")]
    assert stats["aligned"] == 1 and stats["unaligned"] == 0


def test_layout_one_tag_sequence_over_all_words(tmp_path):
    sents = [[["Hello", "."], ["see", "next", "Friday", "at", "4pm"]]]
    emails, stats = thread_gold(write(tmp_path, sents, [["O", "O"] + TAGS]))
    assert [k for k, _ in emails[0]["gold"]] == ["date", "time"] and stats["aligned"] == 1


def test_unalignable_layout_is_counted_not_guessed(tmp_path):
    sents = [[["see", "next", "Friday", "at", "4pm"]]]
    emails, stats = thread_gold(write(tmp_path, sents, [TAGS[:3]]))
    assert emails[0]["gold"] == [] and stats["unaligned"] == 1


def test_one_based_turn_keys(tmp_path):
    sents = [[["see", "next", "Friday", "at", "4pm"]]]
    emails, _ = thread_gold(write(tmp_path, sents, [TAGS], key="turn_1"))
    assert len(emails[0]["gold"]) == 2


def test_align_returns_none_when_lengths_disagree():
    assert align([["a", "b"]], [["O"]]) is None
