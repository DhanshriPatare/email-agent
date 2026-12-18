import csv

from sklearn.feature_extraction.text import HashingVectorizer

from src.common.schema import COLUMNS
from src.data.make_synthetic import generate
from src.eval.embedding_eval import main


def stub_embed(texts, cache=None):
    """Stand-in for the sentence model so the test needs no download."""
    return HashingVectorizer(n_features=64, alternate_sign=False, norm="l2").transform(list(texts)).toarray()


def test_embedding_pipeline_runs_end_to_end(tmp_path):
    for name, seed in (("train", 1), ("dev", 2), ("test", 3)):
        rows = generate(60, seed, 0.3)
        for r in rows:
            r["thread_id"] = f"{name}_{r['thread_id']}"
        with open(tmp_path / f"{name}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=COLUMNS)
            w.writeheader()
            w.writerows(rows)
    main(str(tmp_path / "train.csv"), str(tmp_path / "dev.csv"), str(tmp_path / "test.csv"),
         str(tmp_path / "out.json"), embed_fn=stub_embed, cache_dir=str(tmp_path))
    assert (tmp_path / "out.json").exists()