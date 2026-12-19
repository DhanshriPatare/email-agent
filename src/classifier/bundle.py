"""One saved file holding everything needed to classify an email: model + calibration + thresholds.

    python -m src.classifier.bundle --data data/public/mailex_train.csv data/public/mailex_dev.csv --out models/bundle.joblib

Calibration and per-label thresholds come from out-of-fold scores (same protocol as tune_and_calibrate).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd

from src.classifier.baseline import build_model
from src.common.schema import LABELS
from src.data.io import label_matrix, load_emails
from src.eval.tune_and_calibrate import apply_platt, best_threshold, fit_platt, oof_probs


def fit_bundle(paths, out: str) -> dict:
    pool = pd.concat([load_emails(p) for p in paths], ignore_index=True)
    X, Y, groups = pool["text"], label_matrix(pool), pool["thread_id"].values
    oof = oof_probs(X, Y, groups)
    cals = [fit_platt(oof[:, j], Y[:, j]) for j in range(len(LABELS))]
    cal_oof = apply_platt(cals, oof)
    bundle = {"model": build_model().fit(X, Y), "cals": cals,
              "thr": [best_threshold(cal_oof[:, j], Y[:, j]) for j in range(len(LABELS))], "labels": LABELS}
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, out)
    return bundle


def predict(bundle: dict, text: str):
    """-> (labels that switched on, {label: calibrated probability})"""
    p = apply_platt(bundle["cals"], bundle["model"].predict_proba([text]))[0]
    probs = {l: float(v) for l, v in zip(bundle["labels"], p)}
    return [l for l, v, t in zip(bundle["labels"], p, bundle["thr"]) if v >= t], probs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--out", default="models/bundle.joblib")
    a = ap.parse_args()
    fit_bundle(a.data, a.out)
    print(f"saved {a.out}")
