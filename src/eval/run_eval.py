"""Train the baseline on the TRAIN split, tune nothing on test, report on TEST.

    python -m src.eval.run_eval --data data/synthetic/emails.csv
"""
import argparse
import json
from pathlib import Path

from src.classifier.baseline import build_model, predict_labels
from src.common.schema import LABELS
from src.data.io import label_matrix, load_emails
from src.data.split import split_by_thread_time
from src.eval.metrics import bootstrap_macro_f1_ci, macro_f1, mean_ece, per_label_prf


def run(data_path: str, train_path: str = None, test_path: str = None) -> dict:
    if train_path and test_path:                      # pre-split data (e.g. MailEx): use its own split
        train, test = load_emails(train_path), load_emails(test_path)
        data_desc, sizes = f"{train_path} -> {test_path}", {"train": len(train), "test": len(test)}
    else:                                             # one file: split by thread and time
        df = load_emails(data_path)
        train, val, test = split_by_thread_time(df)
        data_desc, sizes = data_path, {"train": len(train), "val": len(val), "test": len(test)}

    model = build_model()
    model.fit(train["text"], label_matrix(train))          # <-- the actual training step

    y_test = label_matrix(test)
    prob = model.predict_proba(test["text"])                # confidence per label
    pred = predict_labels(prob)                             # confidence >= 0.5 -> label on
    per_label = per_label_prf(y_test, pred)
    return {
        "data": data_desc,
        "sizes": sizes,
        "per_label": per_label,
        "macro_f1": macro_f1(per_label),
        "macro_f1_ci95": bootstrap_macro_f1_ci(y_test, pred, test["thread_id"].values),
        "ece": mean_ece(y_test, prob),
    }


def print_report(r: dict) -> None:
    print(f"\nData: {r['data']}   sizes: {r['sizes']}")
    print(f"{'label':<15}{'precision':>10}{'recall':>9}{'f1':>7}{'support':>9}")
    for name in LABELS:
        v = r["per_label"][name]
        print(f"{name:<15}{v['precision']:>10.3f}{v['recall']:>9.3f}{v['f1']:>7.3f}{v['support']:>9}")
    lo, hi = r["macro_f1_ci95"]
    print(f"\nmacro-F1: {r['macro_f1']:.3f}  (95% CI {lo:.3f} to {hi:.3f})   mean ECE: {r['ece']['mean']:.3f}")
    for name in LABELS:
        if r["per_label"][name]["support"] < 20:
            print(f"WARNING: '{name}' has only {r['per_label'][name]['support']} test examples - treat its score as unreliable.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/synthetic/emails.csv")
    ap.add_argument("--train", help="train CSV (use with --test for pre-split data)")
    ap.add_argument("--test", help="test CSV")
    ap.add_argument("--out", default="reports/baseline_metrics.json")
    a = ap.parse_args()
    result = run(a.data, a.train, a.test)
    print_report(result)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(result, indent=2))
