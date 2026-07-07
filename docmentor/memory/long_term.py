"""Memoria a lungo termine (SQLite locale): cronologia delle sessioni e
preferenze dell'operatore (es. macroarea abituale). Cancellabile con un
comando esplicito (CLI `clear-memory` o API /api/admin/memory DELETE).
"""

from __future__ import annotations

import json
import time
import uuid
from typing import List, Optional

from ..storage import db


def create_session(session_id: Optional[str] = None) -> str:
    sid = session_id or uuid.uuid4().hex[:16]
    conn = db.connect()
    conn.execute(
        "INSERT OR IGNORE INTO sessions(id,created_at) VALUES(?,?)",
        (sid, time.time()),
    )
    conn.commit()
    return sid


def save_message(session_id: str, role: str, content: str) -> None:
    conn = db.connect()
    conn.execute(
        "INSERT INTO messages(session_id,role,content,ts) VALUES(?,?,?,?)",
        (session_id, role, content, time.time()),
    )
    conn.commit()


def load_messages(session_id: str, limit: int = 50) -> List[dict]:
    rows = db.connect().execute(
        "SELECT role, content FROM messages WHERE session_id=? "
        "ORDER BY id DESC LIMIT ?", (session_id, limit),
    ).fetchall()
    return [{"role": r["role"], "content": r["content"]} for r in reversed(rows)]


def save_state(session_id: str, summary: str, current_entity: str) -> None:
    conn = db.connect()
    conn.execute(
        "UPDATE sessions SET summary=?, current_entity=? WHERE id=?",
        (summary, current_entity, session_id),
    )
    conn.commit()


def load_state(session_id: str) -> dict:
    row = db.connect().execute(
        "SELECT summary, current_entity, preferences FROM sessions WHERE id=?",
        (session_id,),
    ).fetchone()
    if not row:
        return {"summary": "", "current_entity": "", "preferences": {}}
    return {
        "summary": row["summary"] or "",
        "current_entity": row["current_entity"] or "",
        "preferences": json.loads(row["preferences"] or "{}"),
    }


def update_preference(session_id: str, key: str, value) -> None:
    state = load_state(session_id)
    prefs = state["preferences"]
    prefs[key] = value
    conn = db.connect()
    conn.execute("UPDATE sessions SET preferences=? WHERE id=?",
                 (json.dumps(prefs), session_id))
    conn.commit()


def habitual_macroarea(session_id: str) -> str:
    """Macroarea abituale = quella più frequente nelle sessioni passate."""
    row = db.connect().execute(
        "SELECT preferences FROM sessions WHERE id=?", (session_id,)
    ).fetchone()
    if row:
        prefs = json.loads(row["preferences"] or "{}")
        counts = prefs.get("macroarea_counts", {})
        if counts:
            return max(counts, key=counts.get)
    return ""


def bump_macroarea(session_id: str, macroarea: str) -> None:
    state = load_state(session_id)
    counts = state["preferences"].get("macroarea_counts", {})
    counts[macroarea] = counts.get(macroarea, 0) + 1
    update_preference(session_id, "macroarea_counts", counts)


def clear_all() -> None:
    """Cancella TUTTA la memoria (sessioni, messaggi, cache risposte)."""
    conn = db.connect()
    for table in ("messages", "sessions", "answer_cache"):
        conn.execute(f"DELETE FROM {table}")
    conn.commit()
