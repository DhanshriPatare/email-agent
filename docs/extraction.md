# Extraction: dates, times and links

Turns an email the classifier marked `meeting` or `deadline_form` into fields the approval queue can use.

## Pieces
| File | Job |
|---|---|
| `src/extract/rules.py` | Regex rules for dates, times and links, plus resolving them to real dates |
| `src/extract/pipeline.py` | `extract_fields(...)`: dates, times, links, best date/time, and a `needs_review` flag |
| `src/extract/llm_fallback.py` | Optional LLM for emails the rules cannot read; its output is validated and grounded |
| `src/data/mailex_spans.py` | Reads the date/time spans MailEx annotators marked (the gold answers) |
| `src/eval/extraction_eval.py` | Scores the extractors against those spans |

## Assumptions (written down on purpose)
- Numeric dates are day-first: 06/01/2025 is 6 January 2025.
- EOD / end of day means 23:59.
- A weekday name means the first such day on or after the email date; "next Friday" is that weekday in the following calendar week (weeks start Monday).
- A month and day with no year means the nearest such date that is not clearly in the past.
- No time zones: everything is the sender's local time.

## How it is evaluated
- Gold = words MailEx annotators tagged as a Date or Time argument of an event.
- A predicted mention is correct if it shares at least half the words of a gold span (one-to-one).
- Precision is a LOWER BOUND: MailEx marks only dates that are event arguments, so a real date elsewhere counts as a false positive.
- Develop and fix rules on the DEV split. Run the TEST split once at the end.
- Resolution (turning "Thursday" into a calendar date) has no gold labels in MailEx, so it is covered by unit tests, not by a score.
- Link extraction has no gold labels either; it is unit-tested only.

## LLM safety design
The email is data, the model has no tools, the JSON is strictly validated, and every date text, time text and
link it returns must literally appear in the email. An injected or invented link is rejected.

## Commands
    python -m src.eval.extraction_eval --split dev --show-errors 15
    python -m src.eval.extraction_eval --split test
    python -m src.eval.extraction_eval --split dev --debug      # only if no gold spans are found
    python -m src.eval.error_analysis --n 20                    # classifier mistakes
