import numpy as np
import pandas as pd

from src.common.schema import COLUMNS, LABELS, parse_labels, to_multihot


def load_emails(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = [c for c in COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["text"] = df["subject"].fillna("") + " . " + df["body"].fillna("")
    return df


def label_matrix(df: pd.DataFrame) -> np.ndarray:
    return np.array([to_multihot(parse_labels(c)) for c in df["labels"]])


__all__ = ["load_emails", "label_matrix", "LABELS"]
