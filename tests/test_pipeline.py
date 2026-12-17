import numpy as np

from src.common.schema import LABELS, parse_labels, to_multihot
from src.data.make_synthetic import generate
from src.data.split import split_by_thread_time
from src.eval.metrics import expected_calibration_error, macro_f1, per_label_prf
import pandas as pd


def _df(seed=1, n=200):
    df = pd.DataFrame(generate(n, seed, 0.3))
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df


def test_generator_is_deterministic_and_labels_valid():
    a, b = generate(50, 3, 0.3), generate(50, 3, 0.3)
    assert a == b
    for row in a:
        parse_labels(row["labels"])  # raises on unknown label


def test_split_has_no_thread_leakage():
    train, val, test = split_by_thread_time(_df())
    t, v, s = set(train.thread_id), set(val.thread_id), set(test.thread_id)
    assert not (t & v) and not (t & s) and not (v & s)


def test_split_is_chronological():
    train, val, test = split_by_thread_time(_df())
    first = lambda d: d.groupby("thread_id")["timestamp"].min()
    assert first(train).max() <= first(val).min() <= first(test).min()


def test_perfect_prediction_gives_macro_f1_one():
    y = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
    assert macro_f1(per_label_prf(y, y)) == 1.0


def test_known_precision_recall():
    y_true = np.array([[1, 0, 0, 0], [1, 0, 0, 0], [0, 0, 0, 0]])
    y_pred = np.array([[1, 0, 0, 0], [0, 0, 0, 0], [1, 0, 0, 0]])
    m = per_label_prf(y_true, y_pred)["meeting"]
    assert m["precision"] == 0.5 and m["recall"] == 0.5


def test_ece_zero_for_perfectly_confident_correct_model():
    y = np.array([1, 0, 1, 0])
    assert expected_calibration_error(y, y.astype(float)) == 0.0


def test_multihot_roundtrip():
    assert to_multihot(["meeting", "reply_needed"]) == [1, 0, 1, 0]
    assert len(LABELS) == 4
