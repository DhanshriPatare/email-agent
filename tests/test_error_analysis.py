import csv

from src.common.schema import COLUMNS
from src.data.make_synthetic import generate
from src.eval.error_analysis import analyse


def test_error_analysis_runs(tmp_path, capsys):
    for name, seed in (("train", 1), ("dev", 2), ("test", 3)):
        rows = generate(60, seed, 0.6)
        for r in rows:
            r["thread_id"] = f"{name}_{r['thread_id']}"
        with open(tmp_path / f"{name}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=COLUMNS)
            w.writeheader()
            w.writerows(rows)
    analyse(str(tmp_path / "train.csv"), str(tmp_path / "dev.csv"), str(tmp_path / "test.csv"), n=3)
    assert "Per-label mistakes" in capsys.readouterr().out
