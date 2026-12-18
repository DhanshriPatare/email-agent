"""Tune thresholds and calibrate probabilities WITHOUT touching the test set.

    python -m src.eval.tune_and_calibrate

How it stays honest:
 1. Train + dev are pooled. 5-fold cross-validation (folds keep whole threads together) gives
    out-of-fold probabilities: every email is scored by a model that never saw it.
 2. Calibration and per-label thresholds are learned from those probabilities only.
 3. The final model is fit on train + dev and scored ONCE on test.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

from src.classifier.baseline import build_model
from src.common.schema import LABELS
from src.data.io import label_matrix, load_emails
from src.eval.metrics import bootstrap_macro_f1_ci, macro_f1, mean_ece, per_label_prf


def oof_probs(X, Y, groups, k=5):
    oof = np.zeros(Y.shape)
    for tr, va in GroupKFold(n_splits=k).split(X, Y, groups):
        m = build_model()
        m.fit(X.iloc[tr], Y[tr])
        oof[va] = m.predict_proba(X.iloc[va])
    return oof


def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p)).reshape(-1, 1)


def fit_platt(p, y):
    """Platt scaling: a 1-D logistic regression that re-maps the model's scores to real frequencies."""
    return LogisticRegression(C=1e6).fit(_logit(p), y)


def apply_platt(cals, P):
    return np.column_stack([c.predict_proba(_logit(P[:, j]))[:, 1] for j, c in enumerate(cals)])


def best_threshold(p, y, grid=np.arange(0.05, 0.96, 0.05)):
    def f1(t):
        pred = p >= t
        tp, fp, fn = (pred & (y == 1)).sum(), (pred & (y == 0)).sum(), (~pred & (y == 1)).sum()
        return 2 * tp / (2 * tp + fp + fn) if tp else 0.0
    return float(max(grid, key=f1))


def evaluate(name, y, prob, thr, groups):
    pred = (prob >= np.array(thr)).astype(int)
    pl = per_label_prf(y, pred)
    lo, hi = bootstrap_macro_f1_ci(y, pred, groups)
    return {"name": name, "macro_f1": macro_f1(pl), "ci": [lo, hi], "ece": mean_ece(y, prob)["mean"],
            "f1": {k: v["f1"] for k, v in pl.items()}, "thresholds": [round(float(t), 2) for t in thr]}


def main(train, dev, test, out):
    pool = pd.concat([load_emails(train), load_emails(dev)], ignore_index=True)
    te = load_emails(test)
    X, Y, g = pool["text"], label_matrix(pool), pool["thread_id"].values
    yt = label_matrix(te)

    oof = oof_probs(X, Y, g)                                         # steps 1-2: learn from out-of-fold only
    cals = [fit_platt(oof[:, j], Y[:, j]) for j in range(len(LABELS))]
    oof_cal = apply_platt(cals, oof)
    thr_raw = [best_threshold(oof[:, j], Y[:, j]) for j in range(len(LABELS))]
    thr_cal = [best_threshold(oof_cal[:, j], Y[:, j]) for j in range(len(LABELS))]

    model = build_model()                                            # step 3: final model, test scored once
    model.fit(X, Y)
    P = model.predict_proba(te["text"])
    tg = te["thread_id"].values
    rows = [evaluate("raw, threshold 0.5 (baseline)", yt, P, [0.5] * 4, tg),
            evaluate("raw + tuned thresholds", yt, P, thr_raw, tg),
            evaluate("calibrated + tuned thresholds", yt, apply_platt(cals, P), thr_cal, tg)]

    print(f"\ntrain+dev: {len(pool)} emails   test: {len(te)} emails")
    print(f"{'variant':<34}{'macro-F1':>9}   {'95% CI':<15}{'ECE':>6}   " + "  ".join(f"{l[:7]:>7}" for l in LABELS))
    for r in rows:
        print(f"{r['name']:<34}{r['macro_f1']:>9.3f}   {r['ci'][0]:.3f}-{r['ci'][1]:.3f}  {r['ece']:>6.3f}   "
              + "  ".join(f"{r['f1'][l]:>7.3f}" for l in LABELS))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/public/mailex_train.csv")
    ap.add_argument("--dev", default="data/public/mailex_dev.csv")
    ap.add_argument("--test", default="data/public/mailex_test.csv")
    ap.add_argument("--out", default="reports/tfidf_calibrated.json")
    a = ap.parse_args()
    main(a.train, a.dev, a.test, a.out)