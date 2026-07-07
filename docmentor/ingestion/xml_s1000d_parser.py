"""Parser dei data module XML S1000D (o affini).

Estrae:
* ``dmCode`` con tutte le componenti — in particolare ``assyCode`` e
  ``infoCode`` — gestendo sia lo standard (attributi di <dmCode/>) sia le
  varianti di progetto con tag autonomi <dmcode>, <assycode>, <infocode>;
* ``techName`` e ``infoName`` da <dmTitle>;
* la struttura procedurale: preliminaryRqmts, passi, WARNING/CAUTION/NOTE.

Gli avvisi di sicurezza NON vengono mai riassunti: sono resi come blocchi
marcati (⚠️ WARNING / ⚠️ CAUTION / NOTA) che il chunker mantiene attaccati
al passo a cui si riferiscono.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

from ..textutils import find_dmc, parse_dmc

_SKIP_TAGS = {"rfu", "remarks", "security", "qa", "brex", "idstatus",
              "identandstatussection", "dmaddres", "dmaddress"}

_SAFETY_TAGS = {"warning": "⚠️ WARNING", "caution": "⚠️ CAUTION", "note": "NOTA"}

_STEP_TAGS = {"proceduralstep", "step", "step1", "step2", "step3", "step4",
              "mainfunc", "levelledpara"}

_BLOCK_TAGS = {"para", "title", "reqcond", "reqcondgroup", "reqpers",
               "reqsupportequips", "reqsupplies", "reqspares", "reqsafety",
               "table", "row", "entry", "figure"} | _STEP_TAGS


@dataclass
class XmlBlock:
    """Blocco logico del data module. kind: testo | passo | sicurezza | prelim."""

    kind: str
    text: str


@dataclass
class ParsedDataModule:
    dmcode: str = ""
    assycode: str = ""
    infocode: str = ""
    techname: str = ""
    infoname: str = ""
    blocks: List[XmlBlock] = field(default_factory=list)

    @property
    def title(self) -> str:
        return " - ".join(p for p in (self.techname, self.infoname) if p)


def _local(tag: str) -> str:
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
    out = {"dmc": "", "assy_code": "", "info_code": ""}
    el = _find_first(root, {"dmcode"})
    if el is not None and el.attrib:
        # Standard S1000D: componenti come attributi di <dmCode/>
        attrs = {k.rsplit("}", 1)[-1].lower(): v for k, v in el.attrib.items()}
        g = lambda k: attrs.get(k, "")
        parts = [
            g("modelidentcode"), g("systemdiffcode"), g("systemcode"),
            g("subsystemcode") + g("subsubsystemcode"), g("assycode"),
            g("disassycode") + g("disassycodevariant"),
            g("infocode") + g("infocodevariant"), g("itemlocationcode"),
        ]
        if all(parts[:7]):
            out["dmc"] = "-".join(p for p in parts if p)
        out["assy_code"], out["info_code"] = g("assycode"), g("infocode")
        if out["assy_code"] or out["info_code"]:
            return out
    # Varianti di progetto: <dmcode>/<dmc> testuali, <assycode>, <infocode>
    if el is not None and not out["dmc"]:
        out["dmc"] = _text_of(el).replace(" ", "")
    if not out["dmc"]:
        legacy = _find_first(root, {"dmc"})
        if legacy is not None:
            out["dmc"] = _text_of(legacy).replace(" ", "")
    assy = _find_first(root, {"assycode"})
    info = _find_first(root, {"infocode"})
    if assy is not None:
        out["assy_code"] = _text_of(assy)
    if info is not None:
        out["info_code"] = _text_of(info)
    if out["dmc"] and not (out["assy_code"] and out["info_code"]):
        f = parse_dmc(out["dmc"])
        out["assy_code"] = out["assy_code"] or f["assy_code"]
        out["info_code"] = out["info_code"] or f["info_code"]
    return out


def _extract_blocks(root: ET.Element) -> List[XmlBlock]:
    content = _find_first(root, {"content"}) or root
    blocks: List[XmlBlock] = []

    def emit(kind: str, text: str) -> None:
        text = text.strip()
        if text and (not blocks or text != blocks[-1].text):
            blocks.append(XmlBlock(kind=kind, text=text))

    def walk(el: ET.Element, in_prelim: bool) -> None:
        tag = _local(el.tag)
        if tag in _SKIP_TAGS:
            return
        if tag in _SAFETY_TAGS:
            emit("sicurezza", f"{_SAFETY_TAGS[tag]}: {_text_of(el)}")
            return
        if tag in ("preliminaryrqmts", "prelreqs"):
            for child in el:
                walk(child, True)
            return
        if tag in _STEP_TAGS:
            # avvisi di sicurezza interni al passo: PRIMA del testo del passo
            safety = [c for c in el.iter() if _local(c.tag) in _SAFETY_TAGS]
            for s in safety:
                emit("sicurezza", f"{_SAFETY_TAGS[_local(s.tag)]}: {_text_of(s)}")
            texts = [
                _text_of(c) for c in el
                if _local(c.tag) not in _SAFETY_TAGS and _local(c.tag) not in _STEP_TAGS
            ]
            step_text = " ".join(t for t in texts if t)
            if step_text:
                emit("prelim" if in_prelim else "passo", step_text)
            for c in el:  # sotto-passi annidati
                if _local(c.tag) in _STEP_TAGS:
                    walk(c, in_prelim)
            return
        if tag in _BLOCK_TAGS:
            emit("prelim" if in_prelim else "testo", _text_of(el))
            return
        for child in el:
            walk(child, in_prelim)

    walk(content, False)
    if not blocks:
        text = _text_of(content)
        if text:
            blocks.append(XmlBlock(kind="testo", text=text))
    return blocks


def parse_data_module(path: Path) -> ParsedDataModule:
    try:
        tree = ET.parse(str(path))
    except ET.ParseError:
        raw = path.read_text(encoding="utf-8", errors="replace")
        raw = re.sub(r"&(?!amp;|lt;|gt;|quot;|apos;|#)", "&amp;", raw)
        tree = ET.ElementTree(ET.fromstring(raw))
    root = tree.getroot()

    dm = _extract_dmcode(root)
    parsed = ParsedDataModule(
        dmcode=dm["dmc"], assycode=dm["assy_code"], infocode=dm["info_code"],
        techname=_text_of(_find_first(root, {"techname"})),
        infoname=_text_of(_find_first(root, {"infoname"})),
        blocks=_extract_blocks(root),
    )
    if not parsed.dmcode:
        # ultimo tentativo: DMC nel nome file (convenzione DMC-....xml)
        parsed.dmcode = find_dmc(path.stem.replace("DMC-", "")) or ""
        if parsed.dmcode:
            f = parse_dmc(parsed.dmcode)
            parsed.assycode = parsed.assycode or f["assy_code"]
            parsed.infocode = parsed.infocode or f["info_code"]
    return parsed
