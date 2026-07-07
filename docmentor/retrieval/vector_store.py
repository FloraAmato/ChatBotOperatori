"""Vector store locale, una collection per agente documentale.

Scelta motivata: al posto di Qdrant/Chroma usiamo matrici numpy salvate su
file (storage/vectors/<collection>.npz). Per corpora da manuali tecnici
(migliaia-decine di migliaia di chunk) la ricerca a prodotto scalare è
questione di millisecondi, non serve alcun servizio esterno da avviare in
ambiente air-gapped e l'interfaccia (upsert/search/delete) resta
sostituibile con Qdrant a parità di contratto.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..settings import get_config


def _safe_name(collection: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "_", collection) or "default"


class VectorStore:
    def __init__(self, storage_dir: Optional[Path] = None):
        base = storage_dir or get_config().storage_dir
        self.dir = base / "vectors"
        self.dir.mkdir(parents=True, exist_ok=True)
        self._cache: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}

    def _path(self, collection: str) -> Path:
        return self.dir / f"{_safe_name(collection)}.npz"

    def _load(self, collection: str) -> Tuple[np.ndarray, np.ndarray]:
        if collection in self._cache:
            return self._cache[collection]
        p = self._path(collection)
        if p.exists():
            data = np.load(p)
            pair = (data["ids"], data["vectors"])
        else:
            pair = (np.zeros(0, dtype=np.int64), np.zeros((0, 0), dtype=np.float32))
        self._cache[collection] = pair
        return pair

    def _save(self, collection: str, ids: np.ndarray, vectors: np.ndarray) -> None:
        np.savez_compressed(self._path(collection), ids=ids, vectors=vectors)
        self._cache[collection] = (ids, vectors)

    # ------------------------------------------------------------------
    def replace_document(self, collection: str, old_ids: Sequence[int],
                         new_ids: Sequence[int], new_vectors: np.ndarray) -> None:
        """Rimuove i vettori dei vecchi chunk e inserisce i nuovi (ingestion
        incrementale)."""
        ids, vectors = self._load(collection)
        if len(ids):
            mask = ~np.isin(ids, np.asarray(list(old_ids), dtype=np.int64))
            ids, vectors = ids[mask], vectors[mask]
        if len(new_ids):
            add_ids = np.asarray(list(new_ids), dtype=np.int64)
            if vectors.size == 0:
                vectors = new_vectors.astype(np.float32)
                ids = add_ids
            else:
                vectors = np.vstack([vectors, new_vectors.astype(np.float32)])
                ids = np.concatenate([ids, add_ids])
        self._save(collection, ids, vectors)

    def search(self, collection: str, query_vec: np.ndarray, top_k: int,
               allowed_ids: Optional[set] = None) -> List[Tuple[int, float]]:
        """Similarità coseno (vettori normalizzati), con pre-filtro sugli id
        ammessi PRIMA del calcolo: filtrare prima è la scelta più efficace
        per qualità e latenza."""
        ids, vectors = self._load(collection)
        if vectors.size == 0:
            return []
        if allowed_ids is not None:
            mask = np.isin(ids, np.asarray(list(allowed_ids), dtype=np.int64))
            ids, vectors = ids[mask], vectors[mask]
            if vectors.size == 0:
                return []
        sims = vectors @ query_vec.astype(np.float32)
        top = np.argsort(-sims)[:top_k]
        return [(int(ids[i]), float(sims[i])) for i in top]

    def collections(self) -> List[str]:
        return [p.stem for p in self.dir.glob("*.npz")]

    def invalidate_cache(self) -> None:
        self._cache.clear()
