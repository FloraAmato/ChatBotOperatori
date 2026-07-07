"""Ricerca ibrida: FTS5/BM25 + densa, con pre-filtri sui metadati e
fusione reciprocal rank fusion (RRF).

Il pre-filtro (macroarea, tipo_procedura, documento) è applicato PRIMA di
entrambe le ricerche: sul lessicale come sotto-select SQL, sul denso come
maschera sugli id. L'embedding della query è calcolato una volta per turno
e condiviso da tutti i sotto-agenti (parametro ``query_vec``).
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

from ..agents.schemas import ChunkMeta
from ..settings import get_config
from ..storage import db
from ..textutils import expand_tokens, tokenize
from .vector_store import VectorStore

_store: Optional[VectorStore] = None


def store() -> VectorStore:
    global _store
    if _store is None:
        _store = VectorStore()
    return _store


def reset_store() -> None:
    global _store
    _store = None


# ---------------------------------------------------------------------------
def _filter_ids(filters: Dict[str, str]) -> Optional[set]:
    """Insieme degli id chunk che rispettano i filtri sui metadati.
    None = nessun filtro (tutto il corpus)."""
    clauses, params = [], []
    for col in ("macroarea", "tipo_procedura", "document", "infocode"):
        val = filters.get(col)
        if val:
            clauses.append(f"{col} = ?")
            params.append(val)
    if filters.get("sistema"):
        clauses.append("(sistema_strumento LIKE ? OR techname LIKE ? OR section LIKE ?)")
        like = f"%{filters['sistema']}%"
        params += [like, like, like]
    if not clauses:
        return None
    rows = db.connect().execute(
        f"SELECT id FROM chunks WHERE {' AND '.join(clauses)}", params
    ).fetchall()
    return {r["id"] for r in rows}


def _fts_query(query: str) -> str:
    """Query FTS5: OR dei token originali (i codici esatti tipo DWALU
    contano) più i sinonimi di dominio, con prefix matching."""
    raw = [t for t in tokenize(query) if t]
    expanded = expand_tokens(raw)
    if not expanded:
        return ""
    terms = []
    for t in expanded[:24]:
        t = t.replace('"', "")
        terms.append(f'"{t}" *' if len(t) >= 3 else f'"{t}"')
    return " OR ".join(terms)


def lexical_search(query: str, top_k: int,
                   allowed_ids: Optional[set]) -> List[Tuple[int, float]]:
    match = _fts_query(query)
    if not match:
        return []
    conn = db.connect()
    try:
        rows = conn.execute(
            "SELECT rowid, bm25(chunks_fts, 1.2, 3.0, 3.0, 2.0) AS rank "
            "FROM chunks_fts WHERE chunks_fts MATCH ? ORDER BY rank LIMIT ?",
            (match, max(top_k * 5, 50)),
        ).fetchall()
    except Exception:
        return []
    out = []
    for r in rows:
        if allowed_ids is not None and r["rowid"] not in allowed_ids:
            continue
        out.append((int(r["rowid"]), -float(r["rank"])))  # bm25: minore=migliore
        if len(out) >= top_k:
            break
    return out


def dense_search(collection: str, query_vec: Optional[np.ndarray], top_k: int,
                 allowed_ids: Optional[set]) -> List[Tuple[int, float]]:
    if query_vec is None:
        return []
    return store().search(collection, query_vec, top_k, allowed_ids)


def rrf_fuse(rankings: List[List[int]], k: int = 60) -> List[Tuple[int, float]]:
    scores: Dict[int, float] = {}
    for ranking in rankings:
        for pos, cid in enumerate(ranking):
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + pos + 1)
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)


# ---------------------------------------------------------------------------
def hybrid_search(query: str, collection: str, filters: Dict[str, str],
                  top_k: int, query_vec: Optional[np.ndarray] = None,
                  ) -> List[Tuple[ChunkMeta, float]]:
    """Ricerca ibrida pre-filtrata. Ritorna (chunk, punteggio RRF)."""
    cfg = get_config()
    rrf_k = int(cfg.get("retrieval.rrf_k", 60))
    allowed = _filter_ids(filters)
    if allowed is not None and not allowed:
        return []  # il filtro non seleziona nulla: inutile cercare

    lex = lexical_search(query, top_k, allowed)
    den = dense_search(collection, query_vec, top_k, allowed)
    if not lex and not den:
        return []
    fused = rrf_fuse([[cid for cid, _ in lex], [cid for cid, _ in den]], rrf_k)
    ids = [cid for cid, _ in fused[:top_k]]
    chunks = db.get_chunks(ids)
    by_id = {c.chunk_id: c for c in chunks}
    return [(by_id[cid], score) for cid, score in fused[:top_k] if cid in by_id]
