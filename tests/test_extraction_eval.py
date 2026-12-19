import json

from src.eval.extraction_eval import evaluate_extractor, main, match_counts, overlap, rules_extract, summarize
from src.data.mailex_spans import load_split

TAGS = ["O", "Request_Meeting:B-Meeting Date", "Request_Meeting:I-Meeting Date", "O", "Request_Meeting:B-Meeting Time"]


def make_tree(tmp_path):
    for split, n in (("dev", 6), ("test", 6)):
        d = tmp_path / split
        d.mkdir()
        for i in range(n):
            thread = {"events": {"turn_0": {"Request_Meeting": {"labels": [TAGS], "triggers": [""], "extras": [""]}}},
                      "sentences": [[["see", "next", "Friday", "at", "4pm"]]]}
            (d / f"{split}{i}.json").write_text(json.dumps(thread))
    return str(tmp_path)


def test_overlap_and_matching():
    assert overlap(["next", "friday"], ["friday"]) == 1.0
    assert match_counts([["friday"], ["4", "pm"]], [["friday"], ["monday"]]) == (1, 1, 1)
    assert match_counts([], [["x"]]) == (0, 1, 0)


def test_rules_score_perfectly_on_clean_fake_data(tmp_path):
    emails, stats = load_split(make_tree(tmp_path), "dev")
    assert stats["aligned"] == 6
    rows = summarize(evaluate_extractor(emails, rules_extract)[0], n_boot=50)
    assert rows["date"]["f1"] == 1.0 and rows["time"]["f1"] == 1.0 and rows["date"]["gold"] == 6


def test_main_prints_and_saves(tmp_path, capsys):
    root = make_tree(tmp_path)
    main(root, "test", str(tmp_path / "out.json"), show_errors=3)
    assert "rules" in capsys.readouterr().out and (tmp_path / "out.json").exists()
