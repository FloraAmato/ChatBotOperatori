"""Strutture dati condivise: il "chunk" documentale con i suoi metadati.

Ogni chunk rappresenta una sezione di un manuale (PDF o XML) e porta con sé
tutto quello che serve per citare la fonte: nome del documento (macroarea +
nome), codice DMC, techName/infoName per gli XML, pagina e link al file.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Optional


@dataclass
class DocChunk:
    """Una sezione indicizzata di un manuale."""

    text: str                       # testo della sezione
    source_file: str                # percorso relativo del file (es. documents/x.pdf)
    doc_name: str                   # nome documento = macroarea + nome
    macro_area: str = ""            # es. "USMA BORDO"
    title: str = ""                 # titolo della sezione / data module
    dmc: str = ""                   # codice DMC completo (se presente)
    assy_code: str = ""             # assyCode estratto dal dmCode
    info_code: str = ""             # infoCode estratto dal dmCode
    tech_name: str = ""             # <techName> (XML S1000D)
    info_name: str = ""             # <infoName> (XML S1000D)
    page_start: Optional[int] = None  # prima pagina della sezione (PDF)
    page_end: Optional[int] = None
    chunk_id: int = 0

    # ------------------------------------------------------------------
    def citation_name(self) -> str:
        """Nome citabile del documento: macroarea + nome.

        Per gli XML S1000D il nome è techName + infoName, come richiesto.
        """
        if self.tech_name or self.info_name:
            parts = [p for p in (self.tech_name, self.info_name) if p]
            return " - ".join(parts)
        if self.title:
            return f"{self.doc_name} - {self.title}"
        return self.doc_name

    def link(self) -> str:
        """Link alla fonte. Per i PDF punta direttamente alla pagina."""
        if self.source_file.lower().endswith(".pdf") and self.page_start:
            return f"{self.source_file}#page={self.page_start}"
        return self.source_file

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict) -> "DocChunk":
        return DocChunk(**d)
