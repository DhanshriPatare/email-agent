"""Leak-free split: whole threads stay together, and test is the NEWEST data.

Why: a random split puts replies from the same conversation in both train and
test, so the model just memorises the thread and the score is inflated.
Splitting by time also mimics real use: train on the past, predict the future.
"""
import pandas as pd


def split_by_thread_time(df: pd.DataFrame, train: float = 0.70, val: float = 0.15):
    first_seen = df.groupby("thread_id")["timestamp"].min().sort_values()
    threads = list(first_seen.index)
    n = len(threads)
    a, b = int(n * train), int(n * (train + val))
    groups = {"train": set(threads[:a]), "val": set(threads[a:b]), "test": set(threads[b:])}
    return tuple(df[df["thread_id"].isin(groups[k])].copy() for k in ("train", "val", "test"))
