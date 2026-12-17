import json

from src.data.from_mailex import convert_all, detok, labels_for_turn


def ev(etype, *args):
    tags = [f"{etype}:B-{a}" for a in args] or ["O"]
    return {etype: {"labels": [tags], "triggers": [""], "extras": [""]}}


def test_mapping_rules():
    assert labels_for_turn(ev("Request_Meeting", "Meeting Date")) == ["meeting", "reply_needed"]
    assert labels_for_turn(ev("Request_Data", "Data Value")) == ["reply_needed"]
    assert labels_for_turn(ev("Deliver_Action_Data", "Action Date")) == ["deadline_form"]
    assert labels_for_turn(ev("Deliver_Action_Data", "Action Description")) == ["fyi"]
    assert labels_for_turn({"O": {"labels": [["O"]]}}) == ["fyi"]
    assert labels_for_turn({}) == ["fyi"]


def test_detok():
    assert detok(["Hello", ",", "see", "you", "Thursday", "."]) == "Hello, see you Thursday."


def test_extra_train_leak_guard(tmp_path):
    def thread(folder, name):
        d = tmp_path / folder
        d.mkdir(exist_ok=True)
        (d / name).write_text(json.dumps({"events": {}, "sentences": [["hi", "there"]]}))
    thread("train", "a.json"); thread("dev", "b.json"); thread("test", "c.json")
    thread("full_data", "a.json"); thread("full_data", "c.json"); thread("full_data", "z.json")
    rows, skipped = convert_all(str(tmp_path), extra_train=["full_data"])
    assert {r["thread_id"] for r in rows["train"]} == {"a", "z"}     # c (a test thread) was kept out
    assert skipped == 2


def test_nested_sentences_and_one_based_turn_keys(tmp_path):
    from src.data.from_mailex import thread_rows
    d = {"events": {"turn_1": ev("Request_Meeting", "Meeting Date"), "turn_2": {"O": {"labels": [["O"]]}}},
         "sentences": [[["Can", "we", "meet", "?"], ["Thursday", "works", "."]], [["Thanks", "."]]]}
    path = tmp_path / "t.json"
    path.write_text(json.dumps(d))
    rows = thread_rows(str(path))
    assert rows[0]["body"] == "Can we meet? Thursday works."
    assert rows[0]["labels"] == "meeting|reply_needed" and rows[1]["labels"] == "fyi"