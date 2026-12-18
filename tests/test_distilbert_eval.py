import csv

from src.common.schema import COLUMNS
from src.data.make_synthetic import generate
from src.eval.distilbert_eval import main


def tiny_loader(tmp_path):
    """A random, tiny DistilBERT with a vocabulary built from the test data - no download needed."""
    def load():
        from transformers import BertTokenizerFast, DistilBertConfig, DistilBertModel
        words = set()
        for name in ("train", "dev", "test"):
            for row in csv.DictReader(open(tmp_path / f"{name}.csv")):
                words.update(row["body"].lower().replace(",", " ").replace(".", " ").split())
        vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + sorted(words)
        vf = tmp_path / "vocab.txt"
        vf.write_text("\n".join(vocab))
        tok = BertTokenizerFast(vocab_file=str(vf), do_lower_case=True)
        cfg = DistilBertConfig(vocab_size=len(vocab), dim=32, hidden_dim=64, n_layers=2, n_heads=2,
                               max_position_embeddings=64)
        return tok, DistilBertModel(cfg)
    return load


def test_distilbert_pipeline_runs_end_to_end(tmp_path):
    for name, seed in (("train", 1), ("dev", 2), ("test", 3)):
        rows = generate(40, seed, 0.3)
        for r in rows:
            r["thread_id"] = f"{name}_{r['thread_id']}"
        with open(tmp_path / f"{name}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=COLUMNS)
            w.writeheader()
            w.writerows(rows)
    main(str(tmp_path / "train.csv"), str(tmp_path / "dev.csv"), str(tmp_path / "test.csv"),
         str(tmp_path / "out.json"), loader=tiny_loader(tmp_path), epochs=2, batch=8, max_len=32)
    assert (tmp_path / "out.json").exists()