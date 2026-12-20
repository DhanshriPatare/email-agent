"""How much the agent may do on its own, set in config/policies.yaml.

    ask        - always wait for approval
    auto       - run without asking, but ONLY a plain 'create', with high confidence and nothing flagged
    draft_only - may prepare a draft, never act on it
    never      - blocked

Updates and cancellations always ask, whatever the setting.
Earned autonomy: if recent approvals were almost always accepted UNCHANGED, suggest promoting 'ask' to 'auto'.
We compare the Wilson lower bound (a cautious estimate of the true approval rate), not the raw rate.
"""
from __future__ import annotations

import math
from pathlib import Path

import yaml

LEVELS = {"ask", "auto", "draft_only", "never"}
DEFAULT_SYNC = {"label_prefix": "Agent", "calendar_name": "Email Agent", "timezone": "Asia/Kolkata",
                "query": "in:inbox newer_than:7d", "max_emails": 50, "drafts": "auto", "events": "auto",
                "min_confidence": 0.7}
SYNC_MODES = {"auto", "ask", "off"}
DEFAULT_POLICY = {
    "policies": {"calendar_event": {"autonomy": "ask", "min_confidence": 0.85},
                 "task": {"autonomy": "ask", "min_confidence": 0.90},
                 "reply_draft": {"autonomy": "draft_only"}, "send_email": {"autonomy": "never"}},
    "earned_autonomy": {"window": 50, "min_decisions": 30, "threshold": 0.90},
    "sync": DEFAULT_SYNC,
}


def load_policy(path: str | None = None) -> dict:
    if not path or not Path(path).exists():
        return DEFAULT_POLICY
    cfg = yaml.safe_load(Path(path).read_text()) or {}
    for kind, c in cfg.get("policies", {}).items():
        if c.get("autonomy") not in LEVELS:
            raise ValueError(f"policy '{kind}': autonomy must be one of {sorted(LEVELS)}")
    sync = {**DEFAULT_SYNC, **cfg.get("sync", {})}
    for key in ("drafts", "events"):
        if sync[key] not in SYNC_MODES:
            raise ValueError(f"sync.{key} must be one of {sorted(SYNC_MODES)}")
    return {"policies": cfg.get("policies", DEFAULT_POLICY["policies"]),
            "earned_autonomy": {**DEFAULT_POLICY["earned_autonomy"], **cfg.get("earned_autonomy", {})},
            "sync": sync}


def decide(policy: dict, kind: str, confidence: float, flags, action: str = "create") -> str:
    cfg = policy["policies"].get(kind, {"autonomy": "ask"})
    level = cfg["autonomy"]
    if level == "never":
        return "block"
    if level in ("ask", "draft_only") or action != "create" or flags:
        return "ask"
    return "auto" if (confidence or 0) >= cfg.get("min_confidence", 0.9) else "ask"


def wilson_lower(successes: int, n: int, z: float = 1.96) -> float:
    if n == 0:
        return 0.0
    p = successes / n
    centre = p + z * z / (2 * n)
    margin = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n)
    return (centre - margin) / (1 + z * z / n)


def earned_autonomy(conn, kind: str, policy: dict) -> dict:
    cfg = policy["earned_autonomy"]
    rows = conn.execute(
        "SELECT status, edited FROM proposals WHERE kind=? AND auto=0 AND decided_at IS NOT NULL"
        " AND status IN ('approved','executed','rejected') ORDER BY decided_at DESC, id DESC LIMIT ?",
        (kind, cfg["window"])).fetchall()
    good = sum(1 for r in rows if r["status"] in ("approved", "executed") and not r["edited"])
    lower = wilson_lower(good, len(rows))
    return {"kind": kind, "decisions": len(rows), "approved_unchanged": good, "lower_bound": round(lower, 3),
            "suggest_promote": len(rows) >= cfg["min_decisions"] and lower >= cfg["threshold"]}
