"""Utilità per i codici DMC (Data Module Code) dello standard S1000D.

Un DMC come ``NA30SMK2AAAAAA-AAAA-HC5-11-1000-02AAA-921A-A`` è composto da:

    modelIdentCode - systemDiffCode - systemCode - subSystem/subSubSystem -
    assyCode - disassyCode+variante - infoCode+variante - itemLocationCode

Da qui estraiamo in particolare ``assyCode`` e ``infoCode``, che servono per
citare correttamente la fonte delle risposte.
"""

from __future__ import annotations

import re
from typing import Optional

# Un DMC è una sequenza di 8-10 gruppi alfanumerici separati da trattini,
# sufficientemente lunga da non confondersi con normali sigle.
DMC_RE = re.compile(r"\b([A-Z0-9]{4,17}(?:-[A-Z0-9]{1,6}){6,9})\b")


def find_dmc(text: str) -> Optional[str]:
    """Cerca un codice DMC nel testo (tollerando l'a-capo interno)."""
    # I PDF spesso spezzano il DMC su due righe: riunisci "XXX-\nYYY".
    joined = re.sub(r"-\s*\n\s*", "-", text)
    m = DMC_RE.search(joined)
    return m.group(1) if m else None


def parse_dmc(dmc: str) -> dict:
    """Scompone un DMC nei suoi campi principali.

    Ritorna un dizionario con (dove individuabili): model_ident_code,
    system_diff_code, system_code, sub_system_code, assy_code,
    disassy_code, info_code, item_location_code.
    """
    parts = dmc.split("-")
    out = {
        "model_ident_code": "",
        "system_diff_code": "",
        "system_code": "",
        "sub_system_code": "",
        "assy_code": "",
        "disassy_code": "",
        "info_code": "",
        "item_location_code": "",
    }
    if len(parts) < 7:
        return out
    out["model_ident_code"] = parts[0]
    out["system_diff_code"] = parts[1]
    out["system_code"] = parts[2]
    out["sub_system_code"] = parts[3]
    out["assy_code"] = parts[4]
    out["disassy_code"] = parts[5]
    # infoCode: primi 3 caratteri del settimo gruppo (es. "921A" -> "921")
    out["info_code"] = parts[6][:3]
    if len(parts) >= 8:
        out["item_location_code"] = parts[7]
    return out
