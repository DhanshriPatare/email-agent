"""Print the emails the classifier gets wrong, most confidently wrong first.

    python -m src.eval.error_analysis --n 20

Trains the TF-IDF model on train+dev (as in tune_and_calibrate), predicts test at threshold 0.5.
Read the output and write down patterns - that paragraph is what interviewers ask about.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from src.classifier.baseline import build_model
from src.common.schema import LABELS
from src.data.io import label_matrix, load_emails


def analyse(train, dev, test, n=20):
    pool = pd.concat([load_emails(train), load_emails(dev)], ignore_index=True)
    te = load_emails(test)
    model = build_model().fit(pool["text"], label_matrix(pool))
    P, Y = model.predict_proba(te["text"]), label_matrix(te)
    pred = (P >= 0.5).astype(int)

    print("\nPer-label mistakes on test:")
    for j, name in enumerate(LABELS):
        fp = int(((pred[:, j] == 1) & (Y[:, j] == 0)).sum())
        fn = int(((pred[:, j] == 0) & (Y[:, j] == 1)).sum())
        print(f"  {name:<15} false alarms (predicted, not true): {fp:>4}   misses (true, not predicted): {fn:>4}")

    wrongness = np.abs(P - Y).max(axis=1)                              # how confidently wrong
    order = np.argsort(-wrongness)
    shown = 0
    print(f"\nThe {n} emails with the biggest mistakes:\n")
    for i in order:
        if (pred[i] == Y[i]).all():
            continue
        true = [l for l, v in zip(LABELS, Y[i]) if v]
        got = [f"{l}({P[i, j]:.2f})" for j, (l, v) in enumerate(zip(LABELS, pred[i])) if v]
        print(f"- true: {true}   predicted: {got}")
        print(f"  {te['text'].iloc[i][:300]!r}\n")
        shown += 1
        if shown >= n:
            break


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/public/mailex_train.csv")
    ap.add_argument("--dev", default="data/public/mailex_dev.csv")
    ap.add_argument("--test", default="data/public/mailex_test.csv")
    ap.add_argument("--n", type=int, default=20)
    a = ap.parse_args()
    analyse(a.train, a.dev, a.test, a.n)
