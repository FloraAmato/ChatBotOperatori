"""Sotto-agenti di sezione: retriever specializzati, veloci e deterministici.

Un sotto-agente per famiglia di sezione/procedura (operazione,
installazione, rimozione, manutenzione, descrizione — mappa infoCode →
agente configurabile in infocode_map.yaml). Nessuna generazione LLM a
questo livello: solo retrieval ibrido pre-filtrato sui metadati della
propria sezione, con cache di retrieval.
"""

from __future__ import annotations

import time
from typing import Dict, Optional

import numpy as np

from ..retrieval import cache
from ..retrieval.hybrid_search import hybrid_search
from ..settings import get_config
from ..storage import db
from .schemas import AgentQuery, RetrievalResult

SECTION_AGENTS = ("operazione", "installazione", "rimozione",
                  "manutenzione", "descrizione")


class SectionAgent:
    def __init__(self, name: str, collection: str):
        self.name = name              # es. "manutenzione"
        self.collection = collection  # collection dell'agente documentale

    def run(self, q: AgentQuery, query_vec: Optional[np.ndarray] = None) -> RetrievalResult:
        t0 = time.perf_counter()
        filters: Dict[str, str] = {**q.filters, "tipo_procedura": self.name}

        cached = cache.get_retrieval(q.query, filters, self.collection)
        if cached is not None:
            chunks = db.get_chunks(cached)
            return RetrievalResult(
                agent=self.name, chunks=chunks,
                scores=[1.0] * len(chunks),
                timings={"retrieval": time.perf_counter() - t0},
            )

        results = hybrid_search(q.query, self.collection, filters,
                                q.top_k, query_vec)
        if not results and filters.get("sistema"):
            # il filtro sul sistema può essere troppo stretto: riprova senza
            soft = {k: v for k, v in filters.items() if k != "sistema"}
            results = hybrid_search(q.query, self.collection, soft,
                                    q.top_k, query_vec)
        cache.put_retrieval(q.query, filters, self.collection,
                            [c.chunk_id for c, _ in results])
        return RetrievalResult(
            agent=self.name,
            chunks=[c for c, _ in results],
            scores=[s for _, s in results],
            timings={"retrieval": time.perf_counter() - t0},
        )
