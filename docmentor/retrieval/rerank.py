"""Reranking opzionale con cross-encoder locale (es. bge-reranker-v2-m3),
applicato SOLO ai pochi candidati già selezionati dalla ricerca ibrida.
Se il modello non è disponibile la funzione è un no-op: l'ordine RRF resta.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

from ..agents.schemas import ChunkMeta
from ..settings import get_config

_model = None
_tried = False


def _load():
    global _model, _tried
    if _tried:
        return _model
    _tried = True
    if not get_config().get("retrieval.rerank", False):
        return None
    try:
        from sentence_transformers import CrossEncoder  # type: ignore

        _model = CrossEncoder(
            str(get_config().get("retrieval.rerank_model")), local_files_only=True
        )
    except Exception:
        _model = None
    return _model


def rerank(query: str, candidates: List[Tuple[ChunkMeta, float]],
           top_k: Optional[int] = None) -> List[Tuple[ChunkMeta, float]]:
    model = _load()
    if model is None or not candidates:
        return candidates[:top_k] if top_k else candidates
    limit = int(get_config().get("retrieval.rerank_candidates", 20))
    pool = candidates[:limit]
    scores = model.predict([(query, c.text[:1500]) for c, _ in pool])
    ranked = sorted(zip((c for c, _ in pool), scores), key=lambda x: x[1], reverse=True)
    out = [(c, float(s)) for c, s in ranked]
    return out[:top_k] if top_k else out
