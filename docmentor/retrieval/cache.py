"""Cache multilivello, tutte locali (SQLite):

1. cache degli embedding — in ``retrieval/embedder.py`` (hash testo→vettore);
2. cache di retrieval — (query normalizzata + filtri) → id dei chunk;
3. cache semantica delle risposte — se una nuova query è quasi identica a
   una già risposta sugli stessi documenti, si riusa la risposta
   dichiarandolo. Invalidazione automatica: ogni voce porta la
   corpus_version e decade a ogni re-ingestion.
"""

from __future__ import annotations

import hashlib
import json
import time
from typing import Dict, List, Optional, Tuple

import numpy as np

from ..settings import get_config
from ..storage import db
from ..textutils import tokenize


def _retr_key(query: str, filters: Dict[str, str], collection: str) -> str:
    norm = " ".join(tokenize(query))
    payload = json.dumps([norm, sorted(filters.items()), collection])
    return hashlib.sha256(payload.encode()).hexdigest()


# ---------------------------------------------------------------------------
# Cache di retrieval
# ---------------------------------------------------------------------------
def get_retrieval(query: str, filters: Dict[str, str], collection: str) -> Optional[List[int]]:
    ttl = float(get_config().get("cache.retrieval_ttl_s", 86400))
    row = db.connect().execute(
        "SELECT chunk_ids, corpus_version, ts FROM retrieval_cache WHERE key=?",
        (_retr_key(query, filters, collection),),
    ).fetchone()
    if not row:
        return None
    if row["corpus_version"] != db.corpus_version() or time.time() - row["ts"] > ttl:
        return None
    return json.loads(row["chunk_ids"])


def put_retrieval(query: str, filters: Dict[str, str], collection: str,
                  chunk_ids: List[int]) -> None:
    conn = db.connect()
    conn.execute(
        "INSERT OR REPLACE INTO retrieval_cache(key,chunk_ids,corpus_version,ts) "
        "VALUES(?,?,?,?)",
        (_retr_key(query, filters, collection), json.dumps(chunk_ids),
         db.corpus_version(), time.time()),
    )
    conn.commit()


# ---------------------------------------------------------------------------
# Cache semantica delle risposte
# ---------------------------------------------------------------------------
def get_answer(query: str, query_vec: Optional[np.ndarray]) -> Optional[Tuple[str, List[int]]]:
    threshold = float(get_config().get("cache.semantic_answer_threshold", 0.92))
    conn = db.connect()
    version = db.corpus_version()
    norm = " ".join(tokenize(query))
    # match esatto sulla query normalizzata
    row = conn.execute(
        "SELECT answer, sources FROM answer_cache WHERE query_norm=? AND corpus_version=? "
        "ORDER BY ts DESC LIMIT 1",
        (norm, version),
    ).fetchone()
    if row:
        return row["answer"], json.loads(row["sources"])
    # match semantico, se abbiamo l'embedding della query
    if query_vec is None:
        return None
    rows = conn.execute(
        "SELECT answer, sources, query_vec FROM answer_cache "
        "WHERE corpus_version=? AND query_vec IS NOT NULL ORDER BY ts DESC LIMIT 200",
        (version,),
    ).fetchall()
    for r in rows:
        vec = np.frombuffer(r["query_vec"], dtype=np.float32)
        if vec.shape == query_vec.shape and float(vec @ query_vec) >= threshold:
            return r["answer"], json.loads(r["sources"])
    return None


def put_answer(query: str, query_vec: Optional[np.ndarray], answer: str,
               source_ids: List[int]) -> None:
    conn = db.connect()
    conn.execute(
        "INSERT INTO answer_cache(query_norm,query_vec,answer,sources,corpus_version,ts) "
        "VALUES(?,?,?,?,?,?)",
        (" ".join(tokenize(query)),
         query_vec.astype(np.float32).tobytes() if query_vec is not None else None,
         answer, json.dumps(source_ids), db.corpus_version(), time.time()),
    )
    conn.commit()
