"""Metrics written by hand so you can see exactly what each number means."""
import numpy as np

from src.common.schema import LABELS


def per_label_prf(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    out = {}
    for j, name in enumerate(LABELS):
        t, p = y_true[:, j], y_pred[:, j]
        tp = int(((t == 1) & (p == 1)).sum())
        fp = int(((t == 0) & (p == 1)).sum())
        fn = int(((t == 1) & (p == 0)).sum())
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        out[name] = {"precision": precision, "recall": recall, "f1": f1, "support": int(t.sum())}
    return out


def macro_f1(per_label: dict) -> float:
    return float(np.mean([v["f1"] for v in per_label.values()]))


def expected_calibration_error(y_true: np.ndarray, prob: np.ndarray, bins: int = 10) -> float:
    """ECE for one binary label. If the model says 0.9, is it right ~90% of the time?
    Bin predictions by confidence; compare average confidence with actual hit rate."""
    edges = np.linspace(0.0, 1.0, bins + 1)
    idx = np.clip(np.digitize(prob, edges[1:-1]), 0, bins - 1)
    total, ece = len(prob), 0.0
    for b in range(bins):
        mask = idx == b
        if mask.any():
            ece += mask.sum() / total * abs(y_true[mask].mean() - prob[mask].mean())
    return float(ece)


def mean_ece(y_true: np.ndarray, prob: np.ndarray) -> dict:
    per = {name: expected_calibration_error(y_true[:, j], prob[:, j]) for j, name in enumerate(LABELS)}
    per["mean"] = float(np.mean(list(per.values())))
    return per
