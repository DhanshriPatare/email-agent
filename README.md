# Email Action Agent - evaluation-first

Stage 1: labels, leak-free split, baseline classifier, metrics.

## Run (from the project folder)
    python -m venv .venv
    .venv\Scripts\activate          # Windows   (Mac/Linux: source .venv/bin/activate)
    pip install -r requirements.txt
    python -m src.data.make_synthetic        # makes data/synthetic/emails.csv
    python -m src.eval.run_eval              # trains + reports
    pytest                                   # 7 tests

## How training works
1. `load_emails` reads a CSV (columns in src/common/schema.py).
2. `split_by_thread_time` -> train (oldest 70% of threads), val, test (newest 15%).
3. `build_model` = TF-IDF features + one logistic regression per label.
4. `model.fit(train_text, train_labels)` learns which words push each label up or down.
5. On test: `predict_proba` gives a confidence per label; >= 0.5 switches the label on.
6. Metrics: per-label precision/recall/F1, macro-F1, calibration error (ECE).

## IMPORTANT
Synthetic data is templated and too easy (macro-F1 = 1.0). It only proves the
pipeline runs. Put your real labeled emails in data/real/emails.csv (same columns) and run:
    python -m src.eval.run_eval --data data/real/emails.csv

## Roadmap
1. [done] Baseline + metrics
2. Real data: labeling workflow + agreement check
3. Stronger models (transformer / LLM) vs baseline
4. Extraction (dates, links) with field-level accuracy
5. Proposals + approval + idempotent Calendar writes
6. Prompt-injection tests, calibration, feedback loop
