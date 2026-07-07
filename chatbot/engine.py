"""Motore RAG del chatbot: ricerca nei manuali, generazione locale,
citazione delle fonti e controllo che la risposta resti nel perimetro
della base di conoscenza.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from . import config, prompts
from .documents import DocChunk
from .llm import BaseBackend, ExtractiveBackend, get_backend
from .memory import ConversationMemory
from .retriever import KnowledgeBase


@dataclass
class Answer:
    text: str                                # risposta completa (con fonti)
    sources: List[DocChunk] = field(default_factory=list)
    confidence: float = 0.0
    from_manuals: bool = True                # False = avviso "fuori manuale"


class ChatEngine:
    def __init__(self, kb: KnowledgeBase, backend: Optional[BaseBackend] = None):
        self.kb = kb
        self.backend = backend or get_backend()
        self.memory = ConversationMemory()

    # ------------------------------------------------------------------
    def ask(self, question: str) -> Answer:
        question = question.strip()
        if not question:
            return Answer(text="Dimmi pure: su quale procedura posso aiutarti?")

        retrieval_query = self.memory.retrieval_query(question)
        results = self.kb.search(retrieval_query)
        # La confidenza è calcolata sui termini della DOMANDA originale:
        # così una domanda fuori argomento non "eredita" la pertinenza
        # del contesto conversazionale precedente.
        confidence = self.kb.confidence(question, results)

        # Nessun riscontro nei manuali: lo dichiariamo apertamente.
        if not results or confidence == 0.0:
            answer = Answer(
                text=prompts.NOT_IN_MANUALS,
                sources=[],
                confidence=confidence,
                from_manuals=False,
            )
            self.memory.add(question, answer.text)
            return answer

        chunks = [c for c, _ in results]
        low_confidence = confidence < config.RETRIEVAL_MIN_SCORE

        body = self._generate(question, chunks)
        parts: List[str] = []
        if low_confidence:
            parts.append(prompts.LOW_CONFIDENCE_BANNER)
        parts.append(body)
        parts.append(self._format_sources(chunks))
        text = "\n\n".join(p for p in parts if p)

        answer = Answer(
            text=text,
            sources=chunks,
            confidence=confidence,
            from_manuals=not low_confidence,
        )
        # In memoria salviamo la risposta senza l'elenco fonti, per non
        # gonfiare il prompt dei turni successivi.
        self.memory.add(question, body)
        return answer

    # ------------------------------------------------------------------
    def _generate(self, question: str, chunks: List[DocChunk]) -> str:
        context = self._format_context(chunks)
        if isinstance(self.backend, ExtractiveBackend):
            return self._extractive_answer(chunks)
        messages = [{"role": "system", "content": prompts.SYSTEM_PROMPT}]
        messages.extend(self.memory.as_messages())
        messages.append(
            {
                "role": "user",
                "content": prompts.CONTEXT_TEMPLATE.format(
                    context=context, question=question
                ),
            }
        )
        try:
            reply = self.backend.chat(messages)
        except Exception as e:  # il motore locale non risponde
            return (
                f"(Il motore LLM locale non è raggiungibile: {e}. "
                "Ti riporto direttamente gli estratti pertinenti dei manuali.)\n\n"
                + self._extractive_answer(chunks)
            )
        return reply or self._extractive_answer(chunks)

    # ------------------------------------------------------------------
    @staticmethod
    def _format_context(chunks: List[DocChunk]) -> str:
        blocks = []
        for i, c in enumerate(chunks, start=1):
            header = f"[{i}] Documento: {c.citation_name()}"
            if c.dmc:
                header += f" | DMC: {c.dmc}"
            if c.page_start:
                header += f" | pagina {c.page_start}"
            blocks.append(f"{header}\n{c.text}")
        return "\n\n---\n\n".join(blocks)

    # ------------------------------------------------------------------
    @staticmethod
    def _extractive_answer(chunks: List[DocChunk]) -> str:
        """Risposta senza LLM: estratti fedeli dei manuali, presentati
        con una cornice didattica minima."""
        top = chunks[: min(3, len(chunks))]
        out = [
            "Vediamo insieme cosa dicono i manuali su questo argomento. "
            "Riporto fedelmente le sezioni pertinenti:"
        ]
        for i, c in enumerate(top, start=1):
            excerpt = c.text if len(c.text) <= 2500 else c.text[:2500] + " [...]"
            out.append(f"[{i}] **{c.citation_name()}**\n{excerpt}")
        out.append(
            "Ricordate sempre di leggere per intero le condizioni di "
            "sicurezza della procedura prima di iniziare a operare."
        )
        return "\n\n".join(out)

    # ------------------------------------------------------------------
    @staticmethod
    def _format_sources(chunks: List[DocChunk]) -> str:
        lines = ["📚 **Fonti (dai manuali in input):**"]
        seen = set()
        # la numerazione resta quella del CONTESTO, così i riferimenti [n]
        # nella risposta del modello corrispondono all'elenco fonti
        for n, c in enumerate(chunks, start=1):
            key = (c.source_file, c.dmc, c.page_start)
            if key in seen:
                continue
            seen.add(key)
            detail_parts = []
            if c.dmc:
                detail_parts.append(f"DMC: `{c.dmc}`")
            if c.assy_code:
                detail_parts.append(f"assyCode: {c.assy_code}")
            if c.info_code:
                detail_parts.append(f"infoCode: {c.info_code}")
            if c.page_start:
                pages = (
                    f"pag. {c.page_start}"
                    if not c.page_end or c.page_end == c.page_start
                    else f"pagg. {c.page_start}-{c.page_end}"
                )
                detail_parts.append(pages)
            details = " — ".join(detail_parts)
            line = f"[{n}] **{c.citation_name()}**"
            if details:
                line += f" — {details}"
            line += f" — [apri il documento]({c.link()})"
            lines.append(line)
        return "\n".join(lines)

    # ------------------------------------------------------------------
    def reset(self) -> None:
        self.memory.clear()
