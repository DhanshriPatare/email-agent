"""Classify one email from the command line.

    python -m src.classifier.predict "Can we meet on Friday at 4 pm?"
"""
import argparse

import joblib

from src.common.schema import LABELS

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("text", help="subject and body of the email, as one string")
    ap.add_argument("--model", default="models/baseline.joblib")
    ap.add_argument("--threshold", type=float, default=0.5)
    a = ap.parse_args()

    model = joblib.load(a.model)
    probs = model.predict_proba([a.text])[0]
    for name, p in zip(LABELS, probs):
        print(f"{name:<15}{p:.2f}  {'<-- ON' if p >= a.threshold else ''}")
