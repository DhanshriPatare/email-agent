"""SQLite storage for the approval queue (stdlib only, no server to install).

The SQL is plain enough to move to Postgres later. The two tables that matter for correctness:
  proposals  - one row per thing the agent wants to do; idem_key is UNIQUE so the same email can never
               create the same proposal twice
  executions - one row per action that really happened, keyed by the same idempotency key
"""
import sqlite3
from datetime import datetime, timezone

SCHEMA = """
CREATE TABLE IF NOT EXISTS proposals (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  idem_key TEXT NOT NULL UNIQUE,
  identity TEXT NOT NULL,              -- thread + kind: which real-world item this is about
  email_id TEXT NOT NULL,
  thread_id TEXT NOT NULL,
  kind TEXT NOT NULL,                  -- calendar_event | task | reply_draft
  action TEXT NOT NULL,                -- create | update | cancel
  payload TEXT NOT NULL,               -- JSON the person can edit
  confidence REAL,
  flags TEXT NOT NULL DEFAULT '[]',    -- JSON list of review reasons
  status TEXT NOT NULL,                -- proposed | approved | rejected | withdrawn | executing | executed | failed
  auto INTEGER NOT NULL DEFAULT 0,     -- 1 if the policy allowed it without asking
  edited INTEGER NOT NULL DEFAULT 0,   -- 1 if the person changed the payload
  created_at TEXT NOT NULL,
  decided_at TEXT
);
CREATE TABLE IF NOT EXISTS executions (
  idem_key TEXT PRIMARY KEY,
  result TEXT NOT NULL,
  at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS audit (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  proposal_id INTEGER,
  event TEXT NOT NULL,
  detail TEXT,
  at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_prop_identity ON proposals(identity);
CREATE INDEX IF NOT EXISTS idx_prop_status ON proposals(status);
"""


def connect(path: str = ":memory:") -> sqlite3.Connection:
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA)
    return conn


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def log(conn, proposal_id, event: str, detail="") -> None:
    conn.execute("INSERT INTO audit(proposal_id, event, detail, at) VALUES (?,?,?,?)",
                 (proposal_id, event, str(detail), now()))


def get(conn, proposal_id):
    return conn.execute("SELECT * FROM proposals WHERE id=?", (proposal_id,)).fetchone()
