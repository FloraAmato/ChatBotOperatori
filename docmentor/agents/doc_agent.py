"""Agente documentale: uno per macroarea (o per manuale, configurabile).

Possiede la propria collection vettoriale e la mappa delle sezioni del
proprio corpus. Riceve la query normalizzata dall'orchestratore, decide
quali sotto-agenti attivare (intento + infoCode), li esegue in PARALLELO
con timeout, aggrega i risultati con deduplica e fusione dei ranking.
"""

from __future__ import annotations

import asyncio
import time
from typing import Dict, List, Optional

import numpy as np

from ..retrieval.hybrid_search import hybrid_search, rrf_fuse
from ..retrieval.rerank import rerank
from ..settings import get_config, get_infocode_map
from ..storage import db
from .schemas import AgentQuery, ChunkMeta, RetrievalResult
from .section_agents import SECTION_AGENTS, SectionAgent


class DocAgent:
    def __init__(self, name: str):
        self.name = name  # macroarea (o nome documento)
        self.collection = name
        self.section_agents = {a: SectionAgent(a, self.collection) for a in SECTION_AGENTS}

    # ------------------------------------------------------------------
    def pick_subagents(self, intent: str) -> List[str]:
        mapping = get_infocode_map().get("intent_to_agents", {})
        wanted = mapping.get(intent) or mapping.get("generico") or list(SECTION_AGENTS)
        max_par = int(get_config().get("agents.max_parallel_subagents", 3))
        # attiva solo sezioni realmente presenti in questo corpus
        rows = db.connect().execute(
            "SELECT DISTINCT tipo_procedura FROM chunks WHERE macroarea=?",
            (self.name,),
        ).fetchall()
        present = {r["tipo_procedura"] for r in rows} or set(SECTION_AGENTS)
        picked = [a for a in wanted if a in present]
        return (picked or list(present))[:max_par]

    # ------------------------------------------------------------------
    async def run(self, q: AgentQuery,
                  query_vec: Optional[np.ndarray] = None) -> RetrievalResult:
        t0 = time.perf_counter()
        cfg = get_config()
        timeout = float(cfg.get("agents.agent_timeout_s", 5.0))
        subagents = self.pick_subagents(q.intent)

        sub_q = q.model_copy()
        sub_q.filters = {**q.filters, "macroarea": self.name}

        async def run_one(agent: SectionAgent) -> Optional[RetrievalResult]:
            try:
                return await asyncio.wait_for(
                    asyncio.to_thread(agent.run, sub_q, query_vec),
                    timeout=timeout,
                )
            except (asyncio.TimeoutError, Exception):
                return None

        results = await asyncio.gather(
            *(run_one(self.section_agents[a]) for a in subagents)
        )
        results = [r for r in results if r is not None and r.chunks]

        fallback = False
        if not results:
            # fallback: ricerca globale non filtrata sul corpus dell'agente
            fallback = True
            global_hits = await asyncio.to_thread(
                hybrid_search, q.query, self.collection,
                {"macroarea": self.name}, q.top_k, query_vec,
            )
            merged = [c for c, _ in global_hits]
        else:
            # fusione dei ranking dei sotto-agenti (RRF) + deduplica
            rankings = [[c.chunk_id for c in r.chunks] for r in results]
            fused = rrf_fuse(rankings, int(cfg.get("retrieval.rrf_k", 60)))
            by_id: Dict[int, ChunkMeta] = {
                c.chunk_id: c for r in results for c in r.chunks
            }
            merged, seen_text = [], set()
            for cid, _ in fused:
                c = by_id.get(cid)
                if c is None:
                    continue
                key = c.text[:200]
                if key in seen_text:
                    continue
                seen_text.add(key)
                merged.append(c)

        final_k = int(cfg.get("retrieval.final_top_k", 8))
        ranked = rerank(q.query, [(c, 1.0) for c in merged], top_k=final_k)
        return RetrievalResult(
            agent=self.name,
            chunks=[c for c, _ in ranked],
            scores=[s for _, s in ranked],
            timings={"doc_agent": time.perf_counter() - t0},
            fallback_used=fallback,
        )
