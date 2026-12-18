"""Sentence embeddings + logistic regression, same honest protocol as tune_and_calibrate.

    pip install sentence-transformers
    python -m src.eval.embedding_eval

A frozen pretrained model turns each email into a vector that captures meaning (not just words).
We train the same one-vs-rest logistic regression on those vectors, choose its strength C and
the calibration/thresholds from out-of-fold scores on train+dev, and score test ONCE.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.multiclass import OneVsRestClassifier

from src.common.schema import LABELS
from src.data.io import label_matrix, load_emails
from src.eval.metrics import macro_f1, per_label_prf
from src.eval.tune_and_calibrate import apply_platt, best_threshold, evaluate, fit_platt

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def embed_texts(texts, cache=None):
    if cache and Path(cache).exists():
        return np.load(cache)
    from sentence_transformers import SentenceTransformer
    E = SentenceTransformer(MODEL_NAME).encode(list(texts), batch_size=64, show_progress_bar=True,
                                               normalize_embeddings=True)
    if cache:
        Path(cache).parent.mkdir(parents=True, exist_ok=True)
        np.save(cache, E)
    return E


def make_clf(C):
    return OneVsRestClassifier(LogisticRegression(C=C, max_iter=3000, class_weight="balanced"))


def oof_feat(F, Y, groups, C, k=5):
    oof = np.zeros(Y.shape)
    for tr, va in GroupKFold(n_splits=k).split(F, Y, groups):
        oof[va] = make_clf(C).fit(F[tr], Y[tr]).predict_proba(F[va])
    return oof


def main(train, dev, test, out, embed_fn=embed_texts, cache_dir="data/public"):
    tr, dv, te = load_emails(train), load_emails(dev), load_emails(test)
    pool = pd.concat([tr, dv], ignore_index=True)
    F = np.vstack([embed_fn(tr["text"], f"{cache_dir}/emb_train_{len(tr)}.npy"),
                   embed_fn(dv["text"], f"{cache_dir}/emb_dev_{len(dv)}.npy")])
    Ft = embed_fn(te["text"], f"{cache_dir}/emb_test_{len(te)}.npy")
    Y, g, yt = label_matrix(pool), pool["thread_id"].values, label_matrix(te)

    best = None                                                   # choose C from out-of-fold scores only
    for C in (1, 10, 100):
        oof = oof_feat(F, Y, g, C)
        score = macro_f1(per_label_prf(Y, (oof >= 0.5).astype(int)))
        print(f"C={C:<4} out-of-fold macro-F1 = {score:.3f}")
        if best is None or score > best[0]:
            best = (score, C, oof)
    _, C, oof = best

    cals = [fit_platt(oof[:, j], Y[:, j]) for j in range(len(LABELS))]
    thr_cal = [best_threshold(apply_platt(cals, oof)[:, j], Y[:, j]) for j in range(len(LABELS))]
    P = make_clf(C).fit(F, Y).predict_proba(Ft)
    tg = te["thread_id"].values
    rows = [evaluate(f"embeddings, threshold 0.5 (C={C})", yt, P, [0.5] * 4, tg),
            evaluate("embeddings, calibrated + tuned", yt, apply_platt(cals, P), thr_cal, tg)]

    print(f"\ntrain+dev: {len(pool)} emails   test: {len(te)} emails   model: {MODEL_NAME}")
    print(f"{'variant':<36}{'macro-F1':>9}   {'95% CI':<15}{'ECE':>6}   " + "  ".join(f"{l[:7]:>7}" for l in LABELS))
    for r in rows:
        print(f"{r['name']:<36}{r['macro_f1']:>9.3f}   {r['ci'][0]:.3f}-{r['ci'][1]:.3f}  {r['ece']:>6.3f}   "
              + "  ".join(f"{r['f1'][l]:>7.3f}" for l in LABELS))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/public/mailex_train.csv")
    ap.add_argument("--dev", default="data/public/mailex_dev.csv")
    ap.add_argument("--test", default="data/public/mailex_test.csv")
    ap.add_argument("--out", default="reports/embeddings.json")
    a = ap.parse_args()
    main(a.train, a.dev, a.test, a.out)