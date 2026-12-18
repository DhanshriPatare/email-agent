"""Fine-tune DistilBERT for the four email labels, with an honest protocol.

    pip install torch transformers
    python -m src.eval.distilbert_eval        # a GPU (Colab) is fast; CPU works but is slower

Protocol (a TF-IDF row is printed beside it so the comparison is apples to apples):
 - train on the TRAIN split only
 - the DEV split picks the best epoch (lowest dev loss), then fits calibration and per-label thresholds
 - TEST is scored once
"""
import argparse
import copy
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

from src.classifier.baseline import build_model
from src.common.schema import LABELS
from src.data.io import label_matrix, load_emails
from src.eval.tune_and_calibrate import apply_platt, best_threshold, evaluate, fit_platt

MODEL_NAME = "distilbert-base-uncased"


class EmailClassifier(nn.Module):
    """DistilBERT encoder + a linear layer with one output per label (multi-label: sigmoid, not softmax)."""

    def __init__(self, encoder, n_labels=len(LABELS)):
        super().__init__()
        self.encoder = encoder
        self.drop = nn.Dropout(0.1)
        self.head = nn.Linear(encoder.config.dim, n_labels)

    def forward(self, input_ids, attention_mask):
        h = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[:, 0]
        return self.head(self.drop(h))


def load_pretrained():
    from transformers import AutoModel, AutoTokenizer
    return AutoTokenizer.from_pretrained(MODEL_NAME), AutoModel.from_pretrained(MODEL_NAME)


def tokenize(tokenizer, texts, max_len):
    return tokenizer(list(texts), truncation=True, max_length=max_len, padding=True, return_tensors="pt")


@torch.no_grad()
def predict(model, enc, device, batch=32):
    model.eval()
    out = []
    for i in range(0, enc["input_ids"].shape[0], batch):
        ids = enc["input_ids"][i:i + batch].to(device)
        mask = enc["attention_mask"][i:i + batch].to(device)
        out.append(torch.sigmoid(model(ids, mask)).cpu().numpy())
    return np.vstack(out)


def bce(p, y):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def finetune(tokenizer, encoder, tr, dv, epochs, lr, batch, max_len, device, seed=0):
    from transformers import get_linear_schedule_with_warmup
    torch.manual_seed(seed)
    model = EmailClassifier(encoder).to(device)
    enc_tr, enc_dv = tokenize(tokenizer, tr["text"], max_len), tokenize(tokenizer, dv["text"], max_len)
    y_tr, y_dv = label_matrix(tr), label_matrix(dv)
    n = len(tr)
    steps = epochs * math.ceil(n / batch)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    loss_fn = nn.BCEWithLogitsLoss()
    yt = torch.tensor(y_tr, dtype=torch.float32)
    best = (float("inf"), None, 0, None)
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            logits = model(enc_tr["input_ids"][idx].to(device), enc_tr["attention_mask"][idx].to(device))
            loss = loss_fn(logits, yt[idx].to(device))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
        p_dv = predict(model, enc_dv, device)
        dev_loss = bce(p_dv, y_dv)
        print(f"epoch {ep}/{epochs}: dev loss {dev_loss:.4f}")
        if dev_loss < best[0]:
            best = (dev_loss, copy.deepcopy(model.state_dict()), ep, p_dv)
    model.load_state_dict(best[1])
    print(f"best epoch: {best[2]}")
    return model, best[3], best[2]


def calibrated_rows(name, y_dev, p_dev, y_test, p_test, groups):
    cals = [fit_platt(p_dev[:, j], y_dev[:, j]) for j in range(len(LABELS))]
    thr = [best_threshold(apply_platt(cals, p_dev)[:, j], y_dev[:, j]) for j in range(len(LABELS))]
    return [evaluate(f"{name}, threshold 0.5", y_test, p_test, [0.5] * len(LABELS), groups),
            evaluate(f"{name}, calibrated + tuned", y_test, apply_platt(cals, p_test), thr, groups)]


def main(train, dev, test, out, loader=load_pretrained, epochs=6, lr=5e-5, batch=16, max_len=256):
    tr, dv, te = load_emails(train), load_emails(dev), load_emails(test)
    y_dev, y_test, tg = label_matrix(dv), label_matrix(te), te["thread_id"].values
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}")

    tokenizer, encoder = loader()
    model, p_dev, best_ep = finetune(tokenizer, encoder, tr, dv, epochs, lr, batch, max_len, device)
    p_test = predict(model, tokenize(tokenizer, te["text"], max_len), device)
    rows = calibrated_rows("DistilBERT", y_dev, p_dev, y_test, p_test, tg)

    tfidf = build_model().fit(tr["text"], label_matrix(tr))           # reference: same protocol
    rows += calibrated_rows("TF-IDF (same protocol)", y_dev, tfidf.predict_proba(dv["text"]),
                            y_test, tfidf.predict_proba(te["text"]), tg)

    print(f"\ntrain: {len(tr)}  dev: {len(dv)}  test: {len(te)} emails   best epoch: {best_ep}")
    print(f"{'variant':<40}{'macro-F1':>9}   {'95% CI':<15}{'ECE':>6}   " + "  ".join(f"{l[:7]:>7}" for l in LABELS))
    for r in rows:
        print(f"{r['name']:<40}{r['macro_f1']:>9.3f}   {r['ci'][0]:.3f}-{r['ci'][1]:.3f}  {r['ece']:>6.3f}   "
              + "  ".join(f"{r['f1'][l]:>7.3f}" for l in LABELS))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/public/mailex_train.csv")
    ap.add_argument("--dev", default="data/public/mailex_dev.csv")
    ap.add_argument("--test", default="data/public/mailex_test.csv")
    ap.add_argument("--out", default="reports/distilbert.json")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--max-len", type=int, default=256)
    a = ap.parse_args()
    main(a.train, a.dev, a.test, a.out, epochs=a.epochs, lr=a.lr, max_len=a.max_len)