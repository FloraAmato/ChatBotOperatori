"""Memoria conversazionale a breve termine.

Finestra degli ultimi N turni verbatim + riassunto incrementale dei turni
più vecchi (deterministico: niente LLM, niente latenza) + tracking
dell'entità corrente — lo strumento/sistema in discussione — usato
dall'orchestratore per risolvere le anafore ("e come si spegne?").
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from ..settings import get_config
from . import long_term


@dataclass
class ConversationMemory:
    session_id: str
    turns: List[Tuple[str, str]] = field(default_factory=list)
    summary: str = ""
    current_entity: str = ""
    current_macroarea: str = ""

    # ------------------------------------------------------------------
    @classmethod
    def load(cls, session_id: str) -> "ConversationMemory":
        long_term.create_session(session_id)
        state = long_term.load_state(session_id)
        mem = cls(session_id=session_id,
                  summary=state["summary"],
                  current_entity=state["current_entity"])
        msgs = long_term.load_messages(session_id, limit=40)
        q: Optional[str] = None
        for m in msgs:
            if m["role"] == "user":
                q = m["content"]
            elif m["role"] == "assistant" and q is not None:
                mem.turns.append((q, m["content"]))
                q = None
        mem._trim()
        return mem

    # ------------------------------------------------------------------
    def add_turn(self, question: str, answer: str, entity: str = "",
                 macroarea: str = "") -> None:
        self.turns.append((question, answer))
        if entity:
            self.current_entity = entity
        if macroarea:
            self.current_macroarea = macroarea
            long_term.bump_macroarea(self.session_id, macroarea)
        self._trim()
        long_term.save_message(self.session_id, "user", question)
        long_term.save_message(self.session_id, "assistant", answer)
        long_term.save_state(self.session_id, self.summary, self.current_entity)

    def _trim(self) -> None:
        max_turns = int(get_config().get("memory.short_term_turns", 6))
        max_chars = int(get_config().get("memory.summary_max_chars", 800))
        while len(self.turns) > max_turns:
            q, a = self.turns.pop(0)
            first = a.split("\n", 1)[0][:150]
            self.summary = (self.summary + f"\n- D: {q[:120]} → R: {first}").strip()
        if len(self.summary) > max_chars:
            self.summary = "…" + self.summary[-max_chars:]

    def clear(self) -> None:
        self.turns.clear()
        self.summary = ""
        self.current_entity = ""

    # ------------------------------------------------------------------
    def as_messages(self) -> List[dict]:
        out: List[dict] = []
        if self.summary:
            out.append({"role": "system",
                        "content": "Riassunto dei turni precedenti:" + self.summary})
        for q, a in self.turns:
            out.append({"role": "user", "content": q})
            # nella cronologia teniamo solo l'inizio delle risposte lunghe
            out.append({"role": "assistant", "content": a[:600]})
        return out

    # ------------------------------------------------------------------
    _ANAPHORA_RE = re.compile(
        r"^\s*(e|ed|anche|invece|ok|poi|quindi|allora)\b|"
        r"\b(lo|la|li|ne|stesso|stessa|questo|questa|quell\w*)\b",
        re.IGNORECASE,
    )

    def is_followup(self, question: str) -> bool:
        if not self.turns:
            return False
        return len(question.split()) <= 7 or bool(self._ANAPHORA_RE.search(question))

    def resolve_query(self, question: str) -> str:
        """Risolve i riferimenti impliciti: alle domande di follow-up viene
        aggiunta l'entità corrente (lo strumento in discussione)."""
        if self.current_entity and self.is_followup(question):
            low = question.lower()
            if self.current_entity.lower() not in low:
                return f"{question} [{self.current_entity}]"
        return question
