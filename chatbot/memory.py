"""Memoria conversazionale del chatbot.

Conserva gli ultimi scambi domanda/risposta e li mette a disposizione:

* del modello, per rispondere tenendo conto del filo del discorso;
* del retriever, per riscrivere le domande di follow-up che da sole
  sarebbero ambigue (es. "e come si spegne?" dopo una domanda sulla CPDU).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Tuple

from . import config


@dataclass
class ConversationMemory:
    turns: List[Tuple[str, str]] = field(default_factory=list)  # (domanda, risposta)
    max_turns: int = config.MEMORY_MAX_TURNS

    def add(self, question: str, answer: str) -> None:
        self.turns.append((question, answer))
        if len(self.turns) > self.max_turns:
            self.turns = self.turns[-self.max_turns :]

    def clear(self) -> None:
        self.turns.clear()

    # ------------------------------------------------------------------
    def as_messages(self) -> List[dict]:
        """Cronologia in formato messaggi per il modello."""
        messages: List[dict] = []
        for q, a in self.turns:
            messages.append({"role": "user", "content": q})
            messages.append({"role": "assistant", "content": a})
        return messages

    # ------------------------------------------------------------------
    _PRONOUN_RE = re.compile(
        r"\b(e |ed |anche |invece |quindi |allora )|(\blo\b|\bla\b|\bli\b|"
        r"\bne\b|\bstesso\b|\bstessa\b|\bquesto\b|\bquesta\b|\bquell)",
        re.IGNORECASE,
    )

    def retrieval_query(self, question: str) -> str:
        """Arricchisce le domande di follow-up con il contesto recente.

        Una domanda breve o piena di riferimenti impliciti ("e come si
        spegne?") viene concatenata ai termini salienti dell'ultima
        domanda, così la ricerca nei manuali resta centrata sull'argomento.
        """
        if not self.turns:
            return question
        is_followup = len(question.split()) <= 6 or bool(
            self._PRONOUN_RE.search(question)
        )
        if not is_followup:
            return question
        last_q = self.turns[-1][0]
        return f"{last_q} {question}"
