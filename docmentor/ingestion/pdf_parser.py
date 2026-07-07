"""Parser PDF con struttura: sezioni, titoli, pagine.

Usa PyMuPDF (veloce, preserva il layout); se non è installato ripiega su
pypdf. Per le pagine scansionate senza testo è previsto un fallback OCR
locale con Tesseract (ita+eng), attivabile da config.

Le pubblicazioni tecniche in stile USMA/S1000D hanno sezioni numerate il
cui titolo è seguito dal codice DMC del data module:

    6.3 - ASU / ANTENNA BOX ASSEMBLY / CALIBRATION NET - Sostituzione
    NA30SMK2AAAAAA-AAAA-HC5-11-1000-02AAA-921A-A ver. 003 ...

Il parser divide il documento in sezioni per data module conservando
titolo, DMC e intervallo di pagine di ogni sezione.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

from ..settings import get_config
from ..textutils import DMC_RE, find_dmc, parse_dmc

_NOISE_RE = re.compile(
    r"^\s*(NON CLASSIFICATO|NAV-.*|Pagina Intenzionalmente Bianca"
    r"|[ivxlc]+\s+Ver\. \d+.*|\d+\s+Ver\. \d+ Emissione .*)\s*$",
    re.IGNORECASE,
)
_SECTION_RE = re.compile(r"^\s*(\d+(?:\.\d+)+)\s*-\s*(.+?)\s*$")
_DM_CONFIRM_RE = re.compile(r"ver\.\s*\d+", re.IGNORECASE)


@dataclass
class PdfSection:
    title: str
    text: str
    page_start: int
    page_end: int
    dmcode: str = ""
    assycode: str = ""
    infocode: str = ""


@dataclass
class ParsedPdf:
    macroarea_hint: str
    name_hint: str
    sections: List[PdfSection] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Estrazione testo per pagina (PyMuPDF -> pypdf -> OCR)
# ---------------------------------------------------------------------------
def _extract_pages(path: Path) -> List[str]:
    try:
        import fitz  # PyMuPDF

        pages: List[str] = []
        with fitz.open(str(path)) as doc:
            for page in doc:
                text = page.get_text("text") or ""
                if not text.strip() and get_config().get("ingestion.ocr_fallback", True):
                    text = _ocr_page(page)
                pages.append(text)
        return pages
    except ImportError:
        pass
    from pypdf import PdfReader  # fallback

    reader = PdfReader(str(path))
    return [(p.extract_text() or "") for p in reader.pages]


def _ocr_page(page) -> str:
    """OCR locale (Tesseract ita+eng) per pagine scansionate. Silenziosamente
    vuoto se pytesseract/tesseract non sono installati."""
    try:
        import io

        import pytesseract  # type: ignore
        from PIL import Image  # type: ignore

        pix = page.get_pixmap(dpi=200)
        img = Image.open(io.BytesIO(pix.tobytes("png")))
        return pytesseract.image_to_string(img, lang="ita+eng")
    except Exception:
        return ""


# ---------------------------------------------------------------------------
# Identità del documento (macroarea + nome dal frontespizio)
# ---------------------------------------------------------------------------
def _doc_identity(first_page: str, path: Path) -> Tuple[str, str]:
    fallback = path.stem.replace("_", " ").strip()
    lines = [l.strip() for l in first_page.splitlines() if l.strip()]
    start = end = None
    for i, line in enumerate(lines):
        if line.upper().startswith("APPLICABILE A"):
            start = i + 1
        if line.upper().startswith("DELLA DITTA"):
            end = i
            break
    if start is not None and end is not None and end > start:
        block = lines[start:end]
        return block[0], " ".join(block[1:])
    return "", fallback


def parse_pdf(path: Path) -> ParsedPdf:
    pages = _extract_pages(path)
    macro_hint, name_hint = _doc_identity(pages[0] if pages else "", path)

    numbered: List[Tuple[int, str]] = []  # (pagina 1-based, riga)
    for pno, text in enumerate(pages, start=1):
        for line in text.splitlines():
            if not _NOISE_RE.match(line):
                numbered.append((pno, line))

    # inizio sezione = titolo numerato con DMC ("ver. NNN") nelle righe seguenti
    boundaries: List[Tuple[int, str]] = []
    for i, (_, line) in enumerate(numbered):
        m = _SECTION_RE.match(line)
        if not m:
            continue
        lookahead = " ".join(l for _, l in numbered[i + 1 : i + 4])
        if DMC_RE.search(lookahead.replace("- ", "-")) and _DM_CONFIRM_RE.search(lookahead):
            boundaries.append((i, f"{m.group(1)} - {m.group(2)}"))

    sections: List[PdfSection] = []

    def add(lines: List[Tuple[int, str]], title: str) -> None:
        body = "\n".join(l for _, l in lines).strip()
        if len(body) < 40:
            return
        dmc = find_dmc(body) or ""
        fields = parse_dmc(dmc) if dmc else {}
        sections.append(
            PdfSection(
                title=title, text=body,
                page_start=lines[0][0], page_end=lines[-1][0],
                dmcode=dmc,
                assycode=fields.get("assy_code", ""),
                infocode=fields.get("info_code", ""),
            )
        )

    if not boundaries:
        if numbered:
            add(numbered, name_hint)
        return ParsedPdf(macro_hint, name_hint, sections)

    # materiale preliminare (indice, abbreviazioni) in blocchi di ~3 pagine
    head = numbered[: boundaries[0][0]]
    block: List[Tuple[int, str]] = []
    first: Optional[int] = None
    for pno, line in head:
        if first is None:
            first = pno
        if pno - first >= 3 and block:
            add(block, "Indice e informazioni preliminari")
            block, first = [], pno
        block.append((pno, line))
    if block:
        add(block, "Indice e informazioni preliminari")

    for bi, (start, title) in enumerate(boundaries):
        end = boundaries[bi + 1][0] if bi + 1 < len(boundaries) else len(numbered)
        add(numbered[start:end], title)

    return ParsedPdf(macro_hint, name_hint, sections)
