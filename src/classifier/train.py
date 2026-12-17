"""Train the baseline on the TRAIN split only, then save it to disk.
The test split stays unseen, so evaluation stays honest.

    python -m src.classifier.train --data data/synthetic/emails.csv
"""
import argparse
from pathlib import Path

import joblib

from src.classifier.baseline import build_model
from src.data.io import label_matrix, load_emails
from src.data.split import split_by_thread_time


def main(data: str, out: str) -> None:
    df = load_emails(data)
    train, _, _ = split_by_thread_time(df)
    model = build_model()
    model.fit(train["text"], label_matrix(train))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, out)
    print(f"Trained on {len(train)} emails -> saved to {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/synthetic/emails.csv")
    ap.add_argument("--out", default="models/baseline.joblib")
    a = ap.parse_args()
    main(a.data, a.out)
