"""Estrazione e sezionamento dei manuali PDF.

I manuali tecnici (pubblicazioni derivate da S1000D, es. USMA) contengono
sezioni numerate il cui titolo è seguito dal codice DMC del data module:

    6.3 - ASU / ANTENNA BOX ASSEMBLY / CALIBRATION NET - Sostituzione
    NA30SMK2AAAAAA-AAAA-HC5-11-1000-02AAA-921A-A ver. 003 Emissione 2022-09-15

Il loader spezza il documento in chunk che coincidono con i data module,
conservando titolo, DMC e numero di pagina per la citazione della fonte.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import List, Tuple

from pypdf import PdfReader

from . import config
from .dmc import DMC_RE, find_dmc, parse_dmc
from .documents import DocChunk

# Righe di servizio da eliminare (intestazioni/piè di pagina).
_NOISE_RE = re.compile(
    r"^\s*(NON CLASSIFICATO|NAV-.*|Pagina Intenzionalmente Bianca"
    r"|[ivxlc]+\s+Ver\. \d+.*|\d+\s+Ver\. \d+ Emissione .*)\s*$",
    re.IGNORECASE,
)

# Titolo di sezione numerata: "6.3 - ASU / ... - Sostituzione"
_SECTION_RE = re.compile(r"^\s*(\d+(?:\.\d+)+)\s*-\s*(.+?)\s*$")

# Il DMC che conferma l'inizio di un data module compare entro poche righe
# dal titolo, seguito da "ver." / "Emissione".
_DM_CONFIRM_RE = re.compile(r"ver\.\s*\d+", re.IGNORECASE)


def _doc_identity(reader: PdfReader, path: Path) -> Tuple[str, str]:
    """Ricava (macroarea, nome) del documento dal frontespizio.

    Il nome del documento è dato dalla macroarea più il nome dell'unità,
    es. "USMA BORDO" + "ANTENNA SENSORS UNIT". In mancanza di frontespizio
    riconoscibile si usa il nome del file.
    """
    fallback = path.stem.replace("_", " ").strip()
    try:
        first = reader.pages[0].extract_text() or ""
    except Exception:
        first = ""
    lines = [l.strip() for l in first.splitlines() if l.strip()]
    start = end = None
    for i, line in enumerate(lines):
        if line.upper().startswith("APPLICABILE A"):
            start = i + 1
        if line.upper().startswith("DELLA DITTA"):
            end = i
            break
    if start is not None and end is not None and end > start:
        block = lines[start:end]
        macro = block[0]
        name = " ".join(block[1:]) if len(block) > 1 else ""
        return macro, name
    # fallback: prova a riconoscere una macroarea nota nel nome file
    m = re.match(r"(USMA \w+)\s+(.*)", fallback, re.IGNORECASE)
    if m:
        return m.group(1), m.group(2)
    return "", fallback


def _clean_page_lines(text: str) -> List[str]:
    return [l for l in text.splitlines() if not _NOISE_RE.match(l)]


def _split_long(text: str) -> List[str]:
    """Divide un testo troppo lungo in sotto-chunk con sovrapposizione."""
    maxc, over = config.CHUNK_MAX_CHARS, config.CHUNK_OVERLAP_CHARS
    if len(text) <= maxc:
        return [text]
    out, start = [], 0
    while start < len(text):
        end = min(start + maxc, len(text))
        # taglia preferibilmente a fine paragrafo
        cut = text.rfind("\n", start + maxc // 2, end)
        if cut == -1 or end == len(text):
            cut = end
        out.append(text[start:cut])
        if cut == len(text):
            break
        start = max(cut - over, start + 1)
    return out


def load_pdf(path: Path) -> List[DocChunk]:
    """Carica un manuale PDF e lo divide in chunk per data module."""
    reader = PdfReader(str(path))
    macro, name = _doc_identity(reader, path)
    doc_name = f"{macro} {name}".strip()
    rel_path = _relative_source(path)

    # (numero_pagina_1based, riga) per tutto il documento
    numbered_lines: List[Tuple[int, str]] = []
    for pno, page in enumerate(reader.pages, start=1):
        try:
            text = page.extract_text() or ""
        except Exception:
            text = ""
        for line in _clean_page_lines(text):
            numbered_lines.append((pno, line))

    # individua gli inizi dei data module: titolo numerato seguito
    # (entro 3 righe) da un DMC con "ver."
    boundaries: List[Tuple[int, str, str]] = []  # (indice_riga, num, titolo)
    for i, (_, line) in enumerate(numbered_lines):
        m = _SECTION_RE.match(line)
        if not m:
            continue
        lookahead = " ".join(l for _, l in numbered_lines[i + 1 : i + 4])
        if DMC_RE.search(lookahead.replace("- ", "-")) and _DM_CONFIRM_RE.search(lookahead):
            boundaries.append((i, m.group(1), m.group(2)))

    chunks: List[DocChunk] = []

    def add_section(lines: List[Tuple[int, str]], title: str) -> None:
        if not lines:
            return
        body = "\n".join(l for _, l in lines).strip()
        if len(body) < 40:  # sezioni vuote o solo intestazione
            return
        dmc = find_dmc(body) or ""
        fields = parse_dmc(dmc) if dmc else {}
        for piece in _split_long(body):
            chunks.append(
                DocChunk(
                    text=piece,
                    source_file=rel_path,
                    doc_name=doc_name,
                    macro_area=macro,
                    title=title,
                    dmc=dmc,
                    assy_code=fields.get("assy_code", ""),
                    info_code=fields.get("info_code", ""),
                    page_start=lines[0][0],
                    page_end=lines[-1][0],
                )
            )

    if not boundaries:
        add_section(numbered_lines, "")
        return chunks

    # materiale prima del primo data module (indice, registrazione modifiche,
    # abbreviazioni): utile per domande tipo "quali manutenzioni esistono?"
    head = numbered_lines[: boundaries[0][0]]
    for block in _split_head(head):
        add_section(block, "Indice e informazioni preliminari")

    for bi, (start, num, title) in enumerate(boundaries):
        end = boundaries[bi + 1][0] if bi + 1 < len(boundaries) else len(numbered_lines)
        add_section(numbered_lines[start:end], f"{num} - {title}")

    return chunks


def _split_head(lines: List[Tuple[int, str]]) -> List[List[Tuple[int, str]]]:
    """Divide il materiale preliminare in blocchi di poche pagine."""
    blocks: List[List[Tuple[int, str]]] = []
    current: List[Tuple[int, str]] = []
    first_page = None
    for pno, line in lines:
        if first_page is None:
            first_page = pno
        if pno - first_page >= 3 and current:
            blocks.append(current)
            current, first_page = [], pno
        current.append((pno, line))
    if current:
        blocks.append(current)
    return blocks


def _relative_source(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(config.ROOT_DIR))
    except ValueError:
        return str(path)
