"""Chunking semantico che rispetta sezioni e procedure.

Regole:
* un chunk non attraversa mai il confine di una sezione/data module;
* un passo non viene MAI separato dall'avviso di sicurezza (WARNING/
  CAUTION/NOTE) che lo precede: avviso e passo viaggiano nello stesso
  blocco atomico;
* le sezioni lunghe sono divise a confine di paragrafo con overlap.

Ogni chunk porta i metadati completi per citazione e pre-filtri:
macroarea, documento, path, pagina o dm_ref, dmCode, assyCode, infoCode,
techName, infoName, sezione, tipo_procedura, sistema_strumento.
"""

from __future__ import annotations

import re
from typing import List

from ..agents.schemas import ChunkMeta
from ..settings import get_config, get_infocode_map
from .pdf_parser import PdfSection
from .xml_s1000d_parser import ParsedDataModule


# ---------------------------------------------------------------------------
# Classificazione tipo_procedura (sotto-agente di appartenenza)
# ---------------------------------------------------------------------------
def agent_for_infocode(infocode: str) -> str:
    mapping = get_infocode_map().get("infocode_to_agent", {})
    if infocode:
        for plen in (3, 2, 1):
            key = infocode[:plen]
            if key in mapping:
                return mapping[key]
    return "descrizione"


def agent_for_title(title: str) -> str:
    mapping = get_infocode_map().get("title_keywords_to_agent", {})
    low = title.lower()
    for kw, agent in mapping.items():
        if kw in low:
            return agent
    return ""


def classify(infocode: str, title: str) -> str:
    """infoCode se disponibile, altrimenti parole chiave del titolo."""
    by_title = agent_for_title(title)
    if infocode:
        by_code = agent_for_infocode(infocode)
        # il titolo vince solo se l'infoCode non era mappato esplicitamente
        return by_code if by_code != "descrizione" or not by_title else by_title
    return by_title or "descrizione"


def extract_sistema(title: str) -> str:
    """Sistema/strumento dal titolo: 'ASU / ANTENNA BOX ... - Sostituzione'
    -> 'ASU / ANTENNA BOX ...'."""
    t = re.sub(r"^\s*\d+(?:\.\d+)*\s*-\s*", "", title)
    return t.rsplit(" - ", 1)[0].strip() if " - " in t else t.strip()


# ---------------------------------------------------------------------------
# Divisione del testo
# ---------------------------------------------------------------------------
def _split_atomic(blocks: List[str], max_chars: int, overlap: int) -> List[str]:
    """Impacchetta blocchi atomici in chunk <= max_chars (un blocco enorme
    resta intero: meglio un chunk lungo che spezzare una procedura)."""
    out: List[str] = []
    buf: List[str] = []
    size = 0
    for b in blocks + [None]:  # None = flush
        blen = len(b) + 1 if b is not None else 0
        if b is not None and (size + blen <= max_chars or not buf):
            buf.append(b)
            size += blen
            continue
        if buf:
            out.append("\n".join(buf).strip())
        if b is None:
            break
        carry = buf[-1] if buf and len(buf[-1]) <= overlap else ""
        buf = ([carry] if carry else []) + [b]
        size = len(carry) + blen
    return [c for c in out if c]


def chunk_pdf_section(sec: PdfSection, macroarea: str, document: str,
                      path: str) -> List[ChunkMeta]:
    cfg = get_config()
    max_chars = int(cfg.get("ingestion.chunk_max_chars", 3500))
    overlap = int(cfg.get("ingestion.chunk_overlap_chars", 250))
    paragraphs = [p for p in re.split(r"\n(?=\S)", sec.text) if p.strip()]
    pieces = _split_atomic(paragraphs, max_chars, overlap)
    tipo = classify(sec.infocode, sec.title)
    return [
        ChunkMeta(
            chunk_id=0, text=piece, macroarea=macroarea, document=document,
            path=path, formato="pdf", page=sec.page_start, page_end=sec.page_end,
            dmcode=sec.dmcode, assycode=sec.assycode, infocode=sec.infocode,
            section=sec.title, tipo_procedura=tipo,
            sistema_strumento=extract_sistema(sec.title),
        )
        for piece in pieces
    ]


def chunk_data_module(dm: ParsedDataModule, macroarea: str, document: str,
                      path: str, dm_ref: str) -> List[ChunkMeta]:
    cfg = get_config()
    max_chars = int(cfg.get("ingestion.chunk_max_chars", 3500))

    # blocchi atomici: ogni avviso di sicurezza si fonde con il blocco
    # successivo (il passo a cui si riferisce) e non può esserne separato
    atomic: List[str] = []
    pending_safety: List[str] = []
    for b in dm.blocks:
        if b.kind == "sicurezza":
            pending_safety.append(b.text)
            continue
        text = b.text
        if b.kind == "passo":
            text = f"– {text}"
        if pending_safety:
            text = "\n".join(pending_safety + [text])
            pending_safety = []
        atomic.append(text)
    if pending_safety:  # avvisi in coda senza passo seguente
        atomic.append("\n".join(pending_safety))

    header = dm.title
    pieces = _split_atomic(atomic, max_chars, overlap=0)
    tipo = classify(dm.infocode, dm.title)
    return [
        ChunkMeta(
            chunk_id=0, text=(f"{header}\n{piece}" if header else piece),
            macroarea=macroarea, document=document, path=path, formato="xml",
            dm_ref=dm_ref, dmcode=dm.dmcode, assycode=dm.assycode,
            infocode=dm.infocode, techname=dm.techname, infoname=dm.infoname,
            section=dm.title, tipo_procedura=tipo,
            sistema_strumento=dm.techname,
        )
        for piece in pieces
    ]
