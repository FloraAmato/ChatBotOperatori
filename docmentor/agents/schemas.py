"""Messaggi tipizzati (Pydantic) scambiati tra gli agenti.

Il protocollo è volutamente minimale: {query, intent, filters, chunks[],
timings}. Nessun ciclo tra agenti; un solo hop orchestratore→documentale.
"""

from __future__ import annotations

from typing import Dict, List, Optional

from pydantic import BaseModel, Field


class ChunkMeta(BaseModel):
    """Un chunk della base di conoscenza, con i metadati per la citazione."""

    chunk_id: int
    text: str
    macroarea: str = ""
    document: str = ""            # nome del documento (senza macroarea)
    path: str = ""
    formato: str = ""             # pdf | xml
    page: Optional[int] = None    # PDF
    page_end: Optional[int] = None
    dm_ref: str = ""              # XML: riferimento al data module
    dmcode: str = ""
    assycode: str = ""
    infocode: str = ""
    techname: str = ""
    infoname: str = ""
    section: str = ""
    tipo_procedura: str = ""      # sotto-agente di appartenenza
    sistema_strumento: str = ""

    @property
    def doc_display_name(self) -> str:
        """«Macroarea – Nome» come richiesto per le citazioni."""
        return f"{self.macroarea} – {self.document}" if self.macroarea else self.document


class AgentQuery(BaseModel):
    """Richiesta normalizzata inviata da orchestratore ad agente documentale
    e da questo ai sotto-agenti."""

    query: str
    intent: str = "generico"
    entities: List[str] = Field(default_factory=list)   # sistemi/codici citati
    filters: Dict[str, str] = Field(default_factory=dict)
    top_k: int = 8


class RetrievalResult(BaseModel):
    """Risposta di un agente di retrieval (documentale o di sezione)."""

    agent: str
    chunks: List[ChunkMeta] = Field(default_factory=list)
    scores: List[float] = Field(default_factory=list)
    timings: Dict[str, float] = Field(default_factory=dict)
    fallback_used: bool = False


class RoutingDecision(BaseModel):
    intent: str = "generico"
    macroaree: List[str] = Field(default_factory=list)
    documents: List[str] = Field(default_factory=list)
    entities: List[str] = Field(default_factory=list)
    codes: List[str] = Field(default_factory=list)       # sigle tipo DWALU
    structured_lookup: bool = False                      # early-exit possibile
    clarification: str = ""                              # domanda di chiarimento
    resolved_query: str = ""                             # query con anafore risolte


class VerificationReport(BaseModel):
    grounded_ratio: float = 1.0
    unsupported_sentences: List[str] = Field(default_factory=list)
    mode: str = "append"
    passed: bool = True


class TurnResult(BaseModel):
    answer: str
    sources: List[ChunkMeta] = Field(default_factory=list)
    verification: Optional[VerificationReport] = None
    timings: Dict[str, float] = Field(default_factory=dict)
    from_cache: bool = False
    out_of_kb: bool = False
    consulted: List[str] = Field(default_factory=list)   # "sto consultando..."
