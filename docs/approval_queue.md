# Approval queue: from email to an action you approved

    email -> classify (bundle) -> extract (dates, links) -> proposals -> YOU approve/edit/reject -> execute (.ics / draft)

## Pieces
| File | Job |
|---|---|
| `src/classifier/bundle.py` | One saved file: model + calibration + per-label thresholds |
| `src/approval/db.py` | SQLite tables: proposals, executions, audit |
| `src/approval/proposals.py` | Builds proposals; dedupe, reschedule -> update, "cancelled" -> cancel |
| `src/approval/policy.py` + `config/policies.yaml` | How much may run without asking; earned-autonomy suggestion |
| `src/approval/executor.py` | approve / reject / execute, exactly-once effect, input validation |
| `src/approval/backends.py` | `FileBackend` (.ics + draft .txt), `FakeCalendar` (tests) |
| `src/approval/drafts.py` | Reply drafts from an untrusted LLM, with checks |
| `src/approval/ingest.py` | Runs emails through the whole pipeline |
| `src/approval/cli.py` | Terminal approval inbox and stats |

## Guarantees (each one has a test)
- Replaying an email changes nothing (idempotency key checked before any side effect).
- The same event in a later email is a duplicate, not a second proposal.
- A new time for an executed event becomes an UPDATE of the same event (stable UID), not a new one.
- "Cancelled" in a later email becomes a CANCEL of that event; if it never ran, the proposal is just withdrawn.
- An approved action takes effect once, even after retries or a crash (claim + executions table + idempotent backend).
- Edited payloads are validated again before running (real dates, plausible range, plain text, http(s) links).
- Auto-run is limited to plain creates above a confidence bar with no flags. Updates, cancels and drafts always ask.
- Reply drafts never send. A draft containing a link or address not in the original email is rejected.
- System withdrawals are not counted as your rejections in the earned-autonomy statistics.

## Honest limits
- SQLite instead of Postgres (no server to install). The SQL is plain and can move to Postgres later.
- It reads emails from a CSV (made with `src.data.from_mbox`) and writes `.ics` files. Live Gmail and Google Calendar
  access is not built; the backend interface is ready for it.
- `llm_clients.py` was not run against a real model in development. Try it once yourself.
- No time zones: event times are floating local times.
- A model trained on MailEx (old Enron email) will do poorly on a college inbox: that gap is a result, not a bug.
- Emails older than about 30 days resolve to past dates and are refused by validation, on purpose.
  `--received-now` exists only for demos with old or synthetic emails.

## Demo (synthetic emails)
    python -m src.classifier.bundle --data data/synthetic/emails.csv --out models/bundle.joblib
    python -m src.approval.ingest --emails data/synthetic/emails.csv --limit 40 --received-now
    python -m src.approval.cli            # a=approve e=edit r=reject s=skip q=quit
    python -m src.approval.cli --stats
Approved events appear in `out/calendar/*.ics`; import one in Google Calendar (Settings > Import & export).
