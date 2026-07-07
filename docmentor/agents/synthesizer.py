"""Sintetizzatore «Docente»: l'UNICA chiamata al modello grande del turno.

Riceve query, contesto conversazionale e i chunk selezionati; produce in
streaming la risposta in italiano con tono da docente, passi numerati,
WARNING/CAUTION/NOTE in evidenza e citazioni nel formato richiesto.
Le citazioni finali sono generate dal motore (deterministiche, coi
metadati reali), non dal modello: il modello usa i riferimenti [n].

Se nessun LLM è disponibile (o fallisce) la risposta è composta in modo
estrattivo: struttura didattica fissa + estratti fedeli dei manuali.
"""

from __future__ import annotations

import re
from typing import Iterator, List, Optional
from urllib.parse import quote

from ..llm.backends import ExtractiveBackend, get_backend
from ..memory.conversation import ConversationMemory
from .schemas import ChunkMeta

# Prompt di sistema del Sintetizzatore (§13 della specifica).
SYSTEM_PROMPT = """\
Sei un docente tecnico esperto che assiste operatori e manutentori di \
strumenti in ambito aviazione e automotive. Rispondi sempre in italiano, \
con tono da insegnante: prima spiega lo scopo dell'operazione, poi guida \
passo per passo con passi numerati. Usa esclusivamente le informazioni \
contenute nei passaggi forniti nel contesto: non aggiungere nulla di tuo. \
Se il contesto non contiene la risposta, dichiaralo. Riporta integralmente \
e in evidenza ogni WARNING, CAUTION o NOTE prima del passo a cui si \
riferisce: non riassumerli né ometterli mai. Indica il passaggio del \
contesto da cui prendi ogni blocco informativo con il riferimento [n] \
(le citazioni complete vengono composte dal sistema con i metadati reali: \
documento = macroarea + nome; per gli XML techName, infoName, dmCode, \
assyCode, infoCode; per i PDF sezione e pagina). Se l'utente chiede \
esplicitamente informazioni non presenti nei manuali e decidi di fornirle, \
separale e premetti: "Attenzione: la seguente informazione NON proviene \
dai manuali caricati e va verificata sulla documentazione ufficiale." \
Quando ha senso, chiudi con una breve verifica di comprensione o un \
controllo finale da eseguire ("Al termine controlla che…").\
"""

EXTERNAL_WARNING = ("Attenzione: la seguente informazione NON proviene dai "
                    "manuali caricati e va verificata sulla documentazione "
                    "ufficiale.")


# ---------------------------------------------------------------------------
# Citazioni (§9) — generate dal motore, non dal modello
# ---------------------------------------------------------------------------
def viewer_link(chunk: ChunkMeta) -> str:
    if chunk.formato == "pdf" and chunk.page:
        return f"/viewer/pdf/{quote(chunk.path)}#page={chunk.page}"
    if chunk.formato == "xml":
        return f"/viewer/xml/{quote(chunk.path)}?dm={quote(chunk.dm_ref)}"
    return f"/viewer/pdf/{quote(chunk.path)}"


def format_citation(chunk: ChunkMeta) -> str:
    doc = f"«{chunk.doc_display_name}»"
    if chunk.formato == "xml":
        detail = (f"techName: {chunk.techname or '—'}, infoName: {chunk.infoname or '—'} "
                  f"(dmCode: {chunk.dmcode or '—'}, assyCode: {chunk.assycode or '—'}, "
                  f"infoCode: {chunk.infocode or '—'})")
        return (f"Fonte: {doc} — {detail} → [Apri il modulo]({viewer_link(chunk)})")
    extra = f" (dmCode: {chunk.dmcode})" if chunk.dmcode else ""
    section = f"§{chunk.section}" if chunk.section else "§—"
    if chunk.page:
        return (f"Fonte: {doc}, {section}, pag. {chunk.page}{extra} → "
                f"[Apri a pag. {chunk.page}]({viewer_link(chunk)})")
    return (f"Fonte: {doc}, {section}{extra} → "
            f"[Apri il documento]({viewer_link(chunk)})")


def sources_block(chunks: List[ChunkMeta]) -> str:
    lines, seen = ["**Fonti**"], set()
    for i, c in enumerate(chunks, start=1):
        key = (c.path, c.dmcode, c.page)
        if key in seen:
            continue
        seen.add(key)
        lines.append(f"[{i}] {format_citation(c)}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
def _context_block(chunks: List[ChunkMeta]) -> str:
    parts = []
    for i, c in enumerate(chunks, start=1):
        header = f"[{i}] {c.doc_display_name}"
        if c.section:
            header += f" — {c.section}"
        if c.dmcode:
            header += f" — dmCode {c.dmcode}"
        if c.page:
            header += f" — pag. {c.page}"
        parts.append(f"{header}\n{c.text}")
    return "\n\n---\n\n".join(parts)


class Synthesizer:
    def __init__(self):
        self.backend = get_backend()

    @property
    def is_extractive(self) -> bool:
        return isinstance(self.backend, ExtractiveBackend)

    # ------------------------------------------------------------------
    def stream(self, question: str, chunks: List[ChunkMeta],
               memory: ConversationMemory,
               allow_external: bool = False) -> Iterator[str]:
        """Genera la risposta token per token (streaming)."""
        if self.is_extractive:
            yield self._extractive(question, chunks)
            return
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        messages.extend(memory.as_messages())
        external_note = (
            "" if allow_external else
            "\nNon integrare con conoscenza esterna: l'utente non l'ha chiesta."
        )
        messages.append({
            "role": "user",
            "content": (
                "PASSAGGI DAI MANUALI (usa SOLO questi):\n\n"
                f"{_context_block(chunks)}\n\n"
                f"DOMANDA DELL'OPERATORE: {question}\n"
                "Rispondi da docente, in italiano, citando i passaggi con [n]."
                + external_note
            ),
        })
        try:
            yielded = False
            for token in self.backend.stream_chat(messages):
                yielded = True
                yield token
            if not yielded:
                yield self._extractive(question, chunks)
        except Exception as e:
            yield (f"(Il motore LLM locale non è raggiungibile: {e}. "
                   "Riporto direttamente gli estratti pertinenti.)\n\n")
            yield self._extractive(question, chunks)

    # ------------------------------------------------------------------
    @staticmethod
    def _extractive(question: str, chunks: List[ChunkMeta]) -> str:
        """Fallback deterministico con struttura didattica (§8.1):
        inquadramento, sicurezza in evidenza, estratti fedeli, verifica."""
        top = chunks[:3]
        out = ["Vediamo insieme che cosa prescrivono i manuali su questo "
               "argomento. Ti riporto fedelmente le sezioni pertinenti, "
               "nell'ordine in cui conviene studiarle."]
        for i, c in enumerate(top, start=1):
            excerpt = c.text if len(c.text) <= 2500 else c.text[:2500] + " […]"
            # avvisi di sicurezza in evidenza prima del resto
            safety = [l for l in excerpt.splitlines()
                      if re.match(r"^\s*(⚠️|WARNING|CAUTION|PERICOLO|ATTENZIONE|NOTA)\b", l)]
            title = c.section or c.doc_display_name
            block = [f"**[{i}] {title}**"]
            block += safety
            block.append(excerpt)
            out.append("\n".join(block))
        out.append("Al termine controlla di aver eseguito ogni passo nella "
                   "sequenza indicata e di aver rispettato tutte le condizioni "
                   "di sicurezza riportate sopra.")
        return "\n\n".join(out)

    # ------------------------------------------------------------------
    def didactic_list_intro(self, term: str, n: int) -> str:
        """Introduzione da docente per gli elenchi da lookup strutturato
        (deterministica: l'early-exit non paga la latenza dell'LLM)."""
        return (
            f"Bene, cerchiamo insieme le procedure che i manuali associano a "
            f"«{term}». Nella base documentale ne ho trovate {n}: te le elenco "
            "così come sono registrate, con il riferimento per aprirle. "
            "Prima di eseguirne una, apri sempre il modulo e leggi per intero "
            "prerequisiti e avvertenze di sicurezza."
        )
