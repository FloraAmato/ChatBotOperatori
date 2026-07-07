"""Utilità di testo condivise: tokenizzazione, stemming leggero italiano,
espansione con sinonimi di dominio, segmentazione in frasi, codici DMC.
"""

from __future__ import annotations

import re
import unicodedata
from functools import lru_cache
from typing import Dict, Iterable, List, Optional, Set

from .settings import get_synonym_groups

_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9_/-]*")

STOPWORDS = {
    "il", "lo", "la", "i", "gli", "le", "un", "una", "uno", "di", "a", "da",
    "in", "con", "su", "per", "tra", "fra", "e", "o", "che", "come", "si",
    "mi", "ti", "ci", "vi", "del", "della", "dello", "dei", "degli", "delle",
    "al", "alla", "allo", "ai", "agli", "alle", "dal", "dalla", "nel",
    "nella", "sul", "sulla", "e'", "sono", "quale", "quali", "cosa", "qual",
    "dice", "dici", "dimmi", "puoi", "essere", "viene", "va", "se", "non",
    "piu", "questo", "questa", "ed", "ad", "associata", "associate",
    "associati", "associato",
}

_SUFFIXES = [
    "azioni", "azione", "amento", "amenti", "imento", "imenti", "atrice",
    "mente", "sione", "sioni", "zione", "zioni", "ativo", "abile", "ibile",
    "anza", "enza", "ando", "endo", "iamo", "iate", "are", "ere", "ire",
    "ato", "ata", "ati", "ate", "uto", "uta", "ito", "ita", "iti", "ite",
    "ano", "ono", "one", "oni", "i", "e", "o", "a",
]


def strip_accents(s: str) -> str:
    return "".join(
        c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn"
    )


def stem(token: str) -> str:
    if len(token) <= 4 or any(ch.isdigit() for ch in token):
        return token
    for suf in _SUFFIXES:
        if token.endswith(suf) and len(token) - len(suf) >= 3:
            return token[: -len(suf)]
    return token


def tokenize(text: str, keep_stopwords: bool = False) -> List[str]:
    text = strip_accents(text.lower())
    toks = _TOKEN_RE.findall(text)
    out = []
    for t in toks:
        t = t.strip("-_/")
        if not t or len(t) < 2:
            continue
        if not keep_stopwords and t in STOPWORDS:
            continue
        out.append(stem(t))
    return out


# ---------------------------------------------------------------------------
# Sinonimi di dominio (da config/synonyms.yaml)
# ---------------------------------------------------------------------------
@lru_cache(maxsize=1)
def synonym_map() -> Dict[str, frozenset]:
    """stem -> gruppo di stems equivalenti."""
    mapping: Dict[str, Set[str]] = {}
    for group in get_synonym_groups():
        stems: Set[str] = set()
        for phrase in group:
            stems.update(tokenize(phrase))
        for s in stems:
            mapping.setdefault(s, set()).update(stems)
    return {k: frozenset(v) for k, v in mapping.items()}


def expand_tokens(tokens: Iterable[str]) -> List[str]:
    out: List[str] = []
    seen: Set[str] = set()
    for t in tokens:
        if t not in seen:
            out.append(t)
            seen.add(t)
        for s in synonym_map().get(t, ()):
            if s not in seen:
                out.append(s)
                seen.add(s)
    return out


# ---------------------------------------------------------------------------
# Frasi (per il verificatore di grounding)
# ---------------------------------------------------------------------------
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?:;])\s+|\n+")


def split_sentences(text: str) -> List[str]:
    parts = _SENT_SPLIT_RE.split(text)
    return [p.strip() for p in parts if p and len(p.strip()) > 2]


# ---------------------------------------------------------------------------
# Codici DMC S1000D
# ---------------------------------------------------------------------------
DMC_RE = re.compile(r"\b([A-Z0-9]{4,17}(?:-[A-Z0-9]{1,6}){6,9})\b")

# Sigla/codice "da operatore": maiuscole/cifre, 3-12 caratteri (es. DWALU).
CODE_RE = re.compile(r"\b([A-Z][A-Z0-9]{2,11})\b")


def find_dmc(text: str) -> Optional[str]:
    joined = re.sub(r"-\s*\n\s*", "-", text)
    m = DMC_RE.search(joined)
    return m.group(1) if m else None


def parse_dmc(dmc: str) -> dict:
    parts = dmc.split("-")
    out = {"model_ident_code": "", "system_code": "", "assy_code": "",
           "disassy_code": "", "info_code": ""}
    if len(parts) >= 7:
        out["model_ident_code"] = parts[0]
        out["system_code"] = parts[2]
        out["assy_code"] = parts[4]
        out["disassy_code"] = parts[5]
        out["info_code"] = parts[6][:3]
    return out
