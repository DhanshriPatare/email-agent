# Email action agent (evaluation-first)

## Goal
Measure, don't demo. Every claim in the README needs a script that reproduces it.

## Scope (v1, do not expand)
- Four labels: meeting, deadline_form, reply_needed, fyi (multi-label)
- Proposals table with approve / edit / reject, then Calendar writes
- Idempotent execution (retries never duplicate events)

## Rules
- Never commit or paste real emails. Real data lives in data/real/ (gitignored).
- Emails are untrusted input: the model that reads raw email has no tools.
- Split by thread AND by time, never randomly.
- Scores on synthetic data are pipeline checks, not results.
