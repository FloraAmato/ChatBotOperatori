"""Caricamento dei data module XML in formato S1000D.

Dal file XML vengono estratti — come richiesto — i valori del tag
``dmCode`` (con i campi ``assyCode`` e ``infoCode``) e i corrispondenti
``techName`` e ``infoName``, che insieme formano il nome citabile del
documento. Il parser è tollerante: gestisce sia le versioni recenti di
S1000D (attributi di <dmCode/>) sia quelle storiche (elementi annidati,
tag in minuscolo come <dmc>, <techname>, <infoname>).
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Optional

from . import config
from .dmc import find_dmc, parse_dmc
from .documents import DocChunk

# Elementi il cui testo non va mostrato all'utente.
_SKIP_TAGS = {"rfu", "remarks", "security", "qa", "brex"}

# Elementi che delimitano blocchi logici (un chunk non li spezza a metà).
_BLOCK_TAGS = {
    "para", "title", "step", "step1", "step2", "step3", "step4",
    "proceduralstep", "warning", "caution", "note", "row", "entry",
    "levelledpara", "table", "figure", "reqcondgroup", "reqcond",
}


def _local(tag: str) -> str:
    """Nome del tag senza namespace, in minuscolo."""
    return tag.rsplit("}", 1)[-1].lower()


def _find_first(root: ET.Element, names: set) -> Optional[ET.Element]:
    for el in root.iter():
        if _local(el.tag) in names:
            return el
    return None


def _text_of(el: Optional[ET.Element]) -> str:
    if el is None:
        return ""
    return " ".join("".join(el.itertext()).split())


def _extract_dmcode(root: ET.Element) -> Dict[str, str]:
    """Estrae il DMC: prima dagli attributi di <dmCode/>, poi dai tag legacy."""
    el = _find_first(root, {"dmcode"})
    out = {"dmc": "", "assy_code": "", "info_code": ""}
    if el is not None and el.attrib:
        attrs = {k.rsplit("}", 1)[-1].lower(): v for k, v in el.attrib.items()}
        get = lambda k: attrs.get(k, "")
        parts = [
            get("modelidentcode"),
            get("systemdiffcode"),
            get("systemcode"),
            get("subsystemcode") + get("subsubsystemcode"),
            get("assycode"),
            get("disassycode") + get("disassycodevariant"),
            get("infocode") + get("infocodevariant"),
            get("itemlocationcode"),
        ]
        if all(parts[:7]):
            out["dmc"] = "-".join(p for p in parts if p)
        out["assy_code"] = get("assycode")
        out["info_code"] = get("infocode")
        if out["assy_code"] or out["info_code"]:
            return out
    # Legacy: <dmc> o <dmcode> con testo, oppure elementi <assycode>/<infocode>
    if el is not None and not out["dmc"]:
        text = _text_of(el)
        if text:
            out["dmc"] = text.replace(" ", "")
    for name in ("dmc",):
        legacy = _find_first(root, {name})
        if legacy is not None and not out["dmc"]:
            out["dmc"] = _text_of(legacy).replace(" ", "")
    assy = _find_first(root, {"assycode"})
    info = _find_first(root, {"infocode"})
    if assy is not None:
        out["assy_code"] = _text_of(assy)
    if info is not None:
        out["info_code"] = _text_of(info)
    if out["dmc"] and not (out["assy_code"] and out["info_code"]):
        fields = parse_dmc(out["dmc"])
        out["assy_code"] = out["assy_code"] or fields.get("assy_code", "")
        out["info_code"] = out["info_code"] or fields.get("info_code", "")
    return out


def _extract_text_blocks(root: ET.Element) -> List[str]:
    """Estrae il contenuto testuale del data module, blocco per blocco."""
    content = _find_first(root, {"content"}) or root
    blocks: List[str] = []

    def walk(el: ET.Element) -> None:
        tag = _local(el.tag)
        if tag in _SKIP_TAGS:
            return
        if tag in _BLOCK_TAGS:
            text = _text_of(el)
            if text and (not blocks or text not in blocks[-1]):
                blocks.append(text)
            return  # il testo dei figli è già incluso
        for child in el:
            walk(child)

    walk(content)
    if not blocks:  # documento senza struttura riconosciuta
        text = _text_of(content)
        if text:
            blocks.append(text)
    return blocks


def load_xml(path: Path) -> List[DocChunk]:
    """Carica un data module XML S1000D e lo trasforma in chunk."""
    try:
        tree = ET.parse(str(path))
    except ET.ParseError:
        # alcuni export contengono entità non standard: ripulisci e riprova
        raw = path.read_text(encoding="utf-8", errors="replace")
        raw = re.sub(r"&(?!amp;|lt;|gt;|quot;|apos;|#)", "&amp;", raw)
        tree = ET.ElementTree(ET.fromstring(raw))
    root = tree.getroot()

    dm = _extract_dmcode(root)
    tech_name = _text_of(_find_first(root, {"techname"}))
    info_name = _text_of(_find_first(root, {"infoname"}))
    if not dm["dmc"]:
        dm["dmc"] = find_dmc(path.stem.replace("DMC-", "")) or ""
        if dm["dmc"]:
            fields = parse_dmc(dm["dmc"])
            dm["assy_code"] = dm["assy_code"] or fields["assy_code"]
            dm["info_code"] = dm["info_code"] or fields["info_code"]

    doc_name = " - ".join(p for p in (tech_name, info_name) if p) or path.stem
    rel_path = _relative_source(path)

    blocks = _extract_text_blocks(root)
    chunks: List[DocChunk] = []
    buf: List[str] = []
    size = 0
    for block in blocks + [None]:  # None = flush finale
        if block is not None and size + len(block) <= config.CHUNK_MAX_CHARS:
            buf.append(block)
            size += len(block) + 1
            continue
        if buf:
            chunks.append(
                DocChunk(
                    text="\n".join(buf).strip(),
                    source_file=rel_path,
                    doc_name=doc_name,
                    macro_area=tech_name,
                    title=info_name or tech_name,
                    dmc=dm["dmc"],
                    assy_code=dm["assy_code"],
                    info_code=dm["info_code"],
                    tech_name=tech_name,
                    info_name=info_name,
                )
            )
        buf = [block] if block else []
        size = len(block) + 1 if block else 0
    return [c for c in chunks if len(c.text) >= 20]


def _relative_source(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(config.ROOT_DIR))
    except ValueError:
        return str(path)
