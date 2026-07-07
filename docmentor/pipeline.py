"""Pipeline end-to-end di un turno di conversazione (§6 della specifica).

1. la memoria risolve i riferimenti anaforici;
2. l'orchestratore classifica (regole, poi eventuale LLM piccolo) e instrada;
3. l'agente documentale attiva i sotto-agenti pertinenti in parallelo;
4. fusione, deduplica, eventuale reranking, selezione dei top chunk;
5. il sintetizzatore genera in streaming la risposta con citazioni;
6. il verificatore valida il grounding secondo la modalità configurata;
7. si loggano i tempi per stadio e si aggiorna la memoria.

L'interfaccia è un async-generator di eventi, condivisa da CLI, API SSE
e batch runner:
    {"type": "status"|"token"|"sources"|"verification"|"done", ...}
"""

from __future__ import annotations

import asyncio
import time
import uuid
from typing import AsyncIterator, Dict, List, Optional

from .agents.doc_agent import DocAgent
from .agents.orchestrator import Orchestrator
from .agents.schemas import AgentQuery, ChunkMeta, TurnResult, VerificationReport
from .agents.synthesizer import Synthesizer, format_citation, sources_block, viewer_link
from .agents.verifier import Verifier
from .llm.backends import get_backend
from .memory.conversation import ConversationMemory
from .retrieval import cache
from .retrieval.embedder import Embedder
from .settings import get_config
from .storage import db


def _out_of_kb_answer(topic: str) -> str:
    """Risposta standard §8.3, con le voci pertinenti dal sommario."""
    docs = db.list_documents()
    voices: List[str] = []
    for d in docs[:8]:
        voices.append(f"«{d['macroarea']} – {d['name']}»")
    listing = ", ".join(voices) if voices else "nessun documento indicizzato"
    return (
        f"Nei manuali caricati non ho trovato informazioni su «{topic}». "
        f"Posso però aiutarti sui contenuti dei documenti indicizzati: {listing}. "
        "Puoi chiedermi, ad esempio, procedure di accensione e spegnimento, "
        "installazione, connessione e disconnessione, oppure le manutenzioni "
        "associate a un componente. Se vuoi che risponda usando conoscenza "
        "generale non tratta dai manuali, chiedimelo esplicitamente."
    )


class ChatPipeline:
    """Un'istanza per processo: gli agenti sono leggeri e senza stato
    condiviso mutabile (tutto lo stato vive in SQLite)."""

    def __init__(self):
        self.orchestrator = Orchestrator()
        self.synthesizer = Synthesizer()
        self.verifier = Verifier()
        self._doc_agents: Dict[str, DocAgent] = {}

    def doc_agent(self, name: str) -> DocAgent:
        if name not in self._doc_agents:
            self._doc_agents[name] = DocAgent(name)
        return self._doc_agents[name]

    def warmup(self) -> None:
        if get_config().get("llm.warmup_on_start", True):
            get_backend().warmup()

    # ------------------------------------------------------------------
    async def run_turn(self, question: str, memory: ConversationMemory,
                       allow_external: bool = False) -> AsyncIterator[dict]:
        turn_id = uuid.uuid4().hex[:12]
        timings: Dict[str, float] = {}
        t_start = time.perf_counter()

        # ---- 1-2. memoria + routing --------------------------------------
        t0 = time.perf_counter()
        decision = self.orchestrator.route(question, memory)
        timings["t_routing"] = time.perf_counter() - t0

        if decision.clarification:
            yield {"type": "token", "text": decision.clarification}
            yield self._done(turn_id, decision.clarification, [], None,
                             timings, t_start, memory, question, decision)
            return

        # ---- early-exit: lookup strutturato ------------------------------
        if decision.structured_lookup:
            t0 = time.perf_counter()
            rows = self.orchestrator.structured_lookup(decision)
            timings["t_retrieval"] = time.perf_counter() - t0
            answer, sources = self._structured_answer(decision, rows)
            yield {"type": "status", "text": "consulto l'indice strutturato dei data module"}
            yield {"type": "token", "text": answer}
            if sources:
                yield {"type": "sources",
                       "sources": [self._source_payload(c) for c in sources]}
            yield self._done(turn_id, answer, sources, None, timings,
                             t_start, memory, question, decision,
                             out_of_kb=not rows)
            return

        # ---- embedding della query: UNA volta per turno -------------------
        t0 = time.perf_counter()
        query_vec = await asyncio.to_thread(
            Embedder.instance().encode_one, decision.resolved_query)
        timings["t_query_embedding"] = time.perf_counter() - t0

        # ---- cache semantica delle risposte -------------------------------
        cached = cache.get_answer(decision.resolved_query, query_vec)
        if cached is not None:
            answer, source_ids = cached
            sources = db.get_chunks(source_ids)
            note = ("(Risposta recuperata dalla cache locale: domanda "
                    "equivalente già posta sugli stessi manuali.)\n\n")
            yield {"type": "token", "text": note + answer}
            if sources:
                yield {"type": "sources",
                       "sources": [self._source_payload(c) for c in sources]}
            timings["t_total"] = time.perf_counter() - t_start
            db.record_timings(turn_id, timings)
            memory.add_turn(question, answer,
                            entity=(decision.entities or [""])[0],
                            macroarea=(decision.macroaree or [""])[0])
            yield {"type": "done", "turn_id": turn_id, "from_cache": True,
                   "timings": timings}
            return

        # ---- 3-4. agenti documentali in parallelo -------------------------
        consulted = [f"{m}" for m in decision.macroaree]
        yield {"type": "status",
               "text": "sto consultando: " + ", ".join(consulted)}
        t0 = time.perf_counter()
        q = AgentQuery(
            query=decision.resolved_query, intent=decision.intent,
            entities=decision.entities,
            filters=({"sistema": decision.entities[0]} if decision.entities else {}),
            top_k=int(get_config().get("retrieval.top_k_per_agent", 8)),
        )
        results = await asyncio.gather(
            *(self.doc_agent(m).run(q, query_vec) for m in decision.macroaree)
        )
        timings["t_retrieval"] = time.perf_counter() - t0

        # fusione tra agenti documentali (round-robin: sono già ordinati)
        merged: List[ChunkMeta] = []
        final_k = int(get_config().get("retrieval.final_top_k", 8))
        pools = [r.chunks for r in results if r.chunks]
        i = 0
        while len(merged) < final_k and any(i < len(p) for p in pools):
            for p in pools:
                if i < len(p) and len(merged) < final_k:
                    if all(p[i].chunk_id != m.chunk_id for m in merged):
                        merged.append(p[i])
            i += 1

        # guardia anti-deriva: i termini informativi della DOMANDA ORIGINALE
        # (non della query arricchita dalla memoria) devono trovare riscontro
        # nei chunk recuperati, altrimenti la domanda è fuori dai manuali
        # anche se il contesto conversazionale ha trascinato dei risultati.
        if merged and not self._question_covered(question, merged):
            merged = []

        if not merged:
            answer = _out_of_kb_answer(decision.resolved_query)
            yield {"type": "token", "text": answer}
            yield self._done(turn_id, answer, [], None, timings, t_start,
                             memory, question, decision, out_of_kb=True)
            return

        # ---- 5. sintesi in streaming --------------------------------------
        strict = self.verifier.mode == "strict"
        t0 = time.perf_counter()
        first_token_at: Optional[float] = None
        body_parts: List[str] = []

        def _synth() -> List[str]:
            return list(self.synthesizer.stream(
                decision.resolved_query, merged, memory, allow_external))

        if strict:
            # modalità strict: genera tutto, verifica, poi mostra
            tokens = await asyncio.to_thread(_synth)
            body = "".join(tokens)
            timings["t_synthesis"] = time.perf_counter() - t0
            t0 = time.perf_counter()
            body, report = self.verifier.verify(body, merged)
            timings["t_verify"] = time.perf_counter() - t0
            if not report.passed:
                body = _out_of_kb_answer(decision.resolved_query)
            first_token_at = time.perf_counter()
            yield {"type": "token", "text": body}
            body_parts = [body]
        else:
            # modalità append: streaming immediato, verifica a fine stream
            loop = asyncio.get_running_loop()
            queue: asyncio.Queue = asyncio.Queue()

            def producer():
                try:
                    for tok in self.synthesizer.stream(
                            decision.resolved_query, merged, memory, allow_external):
                        loop.call_soon_threadsafe(queue.put_nowait, tok)
                finally:
                    loop.call_soon_threadsafe(queue.put_nowait, None)

            producer_task = asyncio.get_running_loop().run_in_executor(None, producer)
            while True:
                tok = await queue.get()
                if tok is None:
                    break
                if first_token_at is None:
                    first_token_at = time.perf_counter()
                body_parts.append(tok)
                yield {"type": "token", "text": tok}
            await producer_task
            timings["t_synthesis"] = time.perf_counter() - t0
            t0 = time.perf_counter()
            verified, report = self.verifier.verify("".join(body_parts), merged)
            timings["t_verify"] = time.perf_counter() - t0
            if not report.passed:
                fallback = ("\n\n⚠️ Il verificatore non ha trovato riscontro "
                            "sufficiente nei manuali per questa risposta. "
                            + _out_of_kb_answer(decision.resolved_query))
                yield {"type": "token", "text": fallback}
                body_parts.append(fallback)
            elif verified != "".join(body_parts):
                # nota correttiva appesa a fine stream
                extra = verified[len("".join(body_parts)):]
                if extra:
                    yield {"type": "token", "text": extra}
                    body_parts.append(extra)

        body = "".join(body_parts)
        timings["t_first_token"] = (
            (first_token_at or time.perf_counter()) - t_start)

        # ---- citazioni (deterministiche, coi metadati reali) --------------
        citations = "\n\n" + sources_block(merged)
        yield {"type": "token", "text": citations}
        yield {"type": "sources",
               "sources": [self._source_payload(c) for c in merged]}
        answer = body + citations

        # cache semantica (solo risposte verificate e non fallback)
        if report.passed:
            cache.put_answer(decision.resolved_query, query_vec, answer,
                             [c.chunk_id for c in merged])

        yield {"type": "verification", "report": report.model_dump()}
        yield self._done(turn_id, answer, merged, report, timings, t_start,
                         memory, question, decision)

    # ------------------------------------------------------------------
    @staticmethod
    def _question_covered(question: str, chunks: List[ChunkMeta]) -> bool:
        from .textutils import synonym_map, tokenize

        q_tokens = set(tokenize(question))
        if not q_tokens:
            return True
        kb_tokens: set = set()
        for c in chunks[:5]:
            kb_tokens.update(tokenize(f"{c.section} {c.techname} {c.text}"))
        syn = synonym_map()
        covered = sum(
            1 for t in q_tokens
            if t in kb_tokens or ({t} | set(syn.get(t, ()))) & kb_tokens
        )
        return covered > 0

    # ------------------------------------------------------------------
    def _structured_answer(self, decision, rows: List[dict]):
        """Risposta per le interrogazioni per codice (§8.4): elenco dal
        lookup, introdotto in tono didattico, senza voci inventate."""
        term = (decision.entities or decision.codes or ["?"])[0]
        if not rows:
            return _out_of_kb_answer(
                f"procedure associate a {term}"), []
        intro = self.synthesizer.didactic_list_intro(term, len(rows))
        chunks: List[ChunkMeta] = []
        lines = [intro, ""]
        for r in rows[:30]:
            c = ChunkMeta(
                chunk_id=0, text="", macroarea=r["macroarea"],
                document=r["document"], path=r["path"], formato=r["formato"],
                dmcode=r["dmcode"] or "", assycode=r["assycode"] or "",
                infocode=r["infocode"] or "", techname=r["techname"] or "",
                infoname=r["infoname"] or "", dm_ref=r["dm_ref"] or "",
                page=r["page"], section=r["infoname"] or "",
            )
            chunks.append(c)
            title = " – ".join(p for p in (c.techname, c.infoname) if p) or c.dmcode
            lines.append(f"– **{title}**\n  {format_citation(c)}")
        if len(rows) > 30:
            lines.append(f"… e altre {len(rows) - 30} voci: restringi la "
                         "ricerca se ti serve un sottoinsieme.")
        return "\n".join(lines), chunks

    # ------------------------------------------------------------------
    @staticmethod
    def _source_payload(c: ChunkMeta) -> dict:
        return {
            "document": c.doc_display_name, "citation": format_citation(c),
            "link": viewer_link(c), "formato": c.formato,
            "page": c.page, "dmcode": c.dmcode, "assycode": c.assycode,
            "infocode": c.infocode, "techname": c.techname,
            "infoname": c.infoname, "section": c.section,
        }

    def _done(self, turn_id: str, answer: str, sources: List[ChunkMeta],
              report: Optional[VerificationReport], timings: Dict[str, float],
              t_start: float, memory: ConversationMemory, question: str,
              decision, out_of_kb: bool = False) -> dict:
        timings["t_total"] = time.perf_counter() - t_start
        timings.setdefault("t_first_token", timings["t_total"])
        db.record_timings(turn_id, timings)
        memory.add_turn(question, answer,
                        entity=(decision.entities or [""])[0],
                        macroarea=(decision.macroaree or [""])[0])
        return {
            "type": "done", "turn_id": turn_id, "timings": timings,
            "out_of_kb": out_of_kb,
            "verification": report.model_dump() if report else None,
        }

    # ------------------------------------------------------------------
    async def answer(self, question: str, memory: ConversationMemory,
                     allow_external: bool = False) -> TurnResult:
        """Esecuzione non-streaming (CLI/batch): raccoglie gli eventi."""
        text_parts: List[str] = []
        sources: List[dict] = []
        verification = None
        timings: Dict[str, float] = {}
        out_of_kb = False
        from_cache = False
        consulted: List[str] = []
        async for ev in self.run_turn(question, memory, allow_external):
            if ev["type"] == "token":
                text_parts.append(ev["text"])
            elif ev["type"] == "sources":
                sources = ev["sources"]
            elif ev["type"] == "status":
                consulted.append(ev["text"])
            elif ev["type"] == "verification":
                verification = ev["report"]
            elif ev["type"] == "done":
                timings = ev.get("timings", {})
                out_of_kb = ev.get("out_of_kb", False)
                from_cache = ev.get("from_cache", False)
                if ev.get("verification"):
                    verification = ev["verification"]
        return TurnResult(
            answer="".join(text_parts),
            sources=[],
            verification=VerificationReport(**verification) if verification else None,
            timings=timings, from_cache=from_cache, out_of_kb=out_of_kb,
            consulted=consulted,
        )
