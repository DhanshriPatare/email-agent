import pytest

from src.approval.db import connect, now
from src.approval.policy import DEFAULT_POLICY, decide, earned_autonomy, load_policy, wilson_lower

AUTO = {"policies": {"task": {"autonomy": "auto", "min_confidence": 0.9}, "calendar_event": {"autonomy": "ask"},
                     "reply_draft": {"autonomy": "draft_only"}, "x": {"autonomy": "never"}},
        "earned_autonomy": {"window": 50, "min_decisions": 30, "threshold": 0.9}}


def test_decide_matrix():
    assert decide(AUTO, "task", 0.95, [], "create") == "auto"
    assert decide(AUTO, "task", 0.80, [], "create") == "ask"              # not confident enough
    assert decide(AUTO, "task", 0.95, ["no date"], "create") == "ask"     # flagged
    assert decide(AUTO, "task", 0.95, [], "update") == "ask"              # updates always ask
    assert decide(AUTO, "task", 0.95, [], "cancel") == "ask"
    assert decide(AUTO, "calendar_event", 0.99, [], "create") == "ask"
    assert decide(AUTO, "reply_draft", 0.99, [], "create") == "ask"
    assert decide(AUTO, "x", 0.99, [], "create") == "block"
    assert decide(DEFAULT_POLICY, "calendar_event", 0.99, [], "create") == "ask"


def test_wilson_lower_bound_is_cautious():
    assert wilson_lower(0, 0) == 0.0
    assert wilson_lower(30, 30) < 0.9 < wilson_lower(40, 40)
    assert wilson_lower(8, 10) < 0.8


def add(conn, i, status, edited=0):
    conn.execute("INSERT INTO proposals(idem_key, identity, email_id, thread_id, kind, action, payload, status, edited,"
                 " created_at, decided_at) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                 (f"k{i}", f"t{i}:task", f"e{i}", f"t{i}", "task", "create", "{}", status, edited, now(), now()))
    conn.commit()


def test_earned_autonomy_needs_many_clean_approvals():
    conn = connect()
    for i in range(40):
        add(conn, i, "executed")
    assert earned_autonomy(conn, "task", AUTO)["suggest_promote"] is True
    conn2 = connect()
    for i in range(40):
        add(conn2, i, "executed", edited=1 if i < 10 else 0)               # many edits
    assert earned_autonomy(conn2, "task", AUTO)["suggest_promote"] is False
    conn3 = connect()
    for i in range(10):
        add(conn3, i, "executed")                                          # too few decisions
    assert earned_autonomy(conn3, "task", AUTO)["suggest_promote"] is False


def test_load_policy(tmp_path):
    assert load_policy(None) == DEFAULT_POLICY and load_policy(str(tmp_path / "missing.yaml")) == DEFAULT_POLICY
    good = tmp_path / "p.yaml"
    good.write_text("policies:\n  task: {autonomy: auto, min_confidence: 0.8}\n")
    assert load_policy(str(good))["policies"]["task"]["autonomy"] == "auto"
    assert load_policy(str(good))["earned_autonomy"]["window"] == 50
    bad = tmp_path / "bad.yaml"
    bad.write_text("policies:\n  task: {autonomy: yolo}\n")
    with pytest.raises(ValueError):
        load_policy(str(bad))


def test_system_withdrawals_do_not_count_as_human_rejections():
    conn = connect()
    for i in range(40):
        add(conn, i, "executed")
    for i in range(40, 60):
        add(conn, i, "withdrawn")
    e = earned_autonomy(conn, "task", AUTO)
    assert e["decisions"] == 40 and e["suggest_promote"] is True
