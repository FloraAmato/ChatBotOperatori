"""Embedding locali con cache persistente.

Modello consigliato: BGE-M3 o multilingual-e5-large via sentence-transformers
(scaricato una tantum in fase di setup, poi tutto offline). Se il pacchetto
o il modello non sono disponibili, la piattaforma lavora in modalità
solo-lessicale (FTS5/BM25): nessun errore, qualità leggermente inferiore.

La cache (hash del testo -> vettore) è in SQLite e viene riusata anche
dall'ingestion incrementale.
"""

from __future__ import annotations

import hashlib
import time
from typing import List, Optional

import numpy as np

from ..settings import get_config
from ..storage import db


class Embedder:
    _instance: Optional["Embedder"] = None

    def __init__(self):
        self.model_name = str(get_config().get("embeddings.model", ""))
        self._model = None
        self._tried = False

    @classmethod
    def instance(cls) -> "Embedder":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    # ------------------------------------------------------------------
    def _load_model(self):
        if self._tried:
            return self._model
        self._tried = True
        enabled = get_config().get("embeddings.enabled", "auto")
        if enabled in (False, "false", "off"):
            return None
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore

            # local_files_only: mai scaricare a runtime (air-gapped)
            self._model = SentenceTransformer(self.model_name, local_files_only=True)
        except Exception:
            self._model = None
            if enabled in (True, "true", "on"):
                raise RuntimeError(
                    f"Embeddings richiesti ma il modello locale '{self.model_name}' "
                    "non è disponibile. Scaricalo una tantum (vedi README) o "
                    "imposta embeddings.enabled: auto."
                )
        return self._model

    @property
    def available(self) -> bool:
        return self._load_model() is not None

    @property
    def dim(self) -> int:
        model = self._load_model()
        return int(model.get_sentence_embedding_dimension()) if model else 0

    # ------------------------------------------------------------------
    @staticmethod
    def _hash(text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def encode(self, texts: List[str]) -> Optional[np.ndarray]:
        """Embedding normalizzati, con cache SQLite. None se non disponibili."""
        model = self._load_model()
        if model is None:
            return None
        conn = db.connect()
        vectors: List[Optional[np.ndarray]] = [None] * len(texts)
        missing_idx: List[int] = []
        for i, t in enumerate(texts):
            row = conn.execute(
                "SELECT vector FROM emb_cache WHERE text_hash=? AND model=?",
                (self._hash(t), self.model_name),
            ).fetchone()
            if row:
                vectors[i] = np.frombuffer(row["vector"], dtype=np.float32)
            else:
                missing_idx.append(i)
        if missing_idx:
            fresh = model.encode(
                [texts[i] for i in missing_idx],
                normalize_embeddings=True, show_progress_bar=False,
            ).astype(np.float32)
            now = time.time()
            for j, i in enumerate(missing_idx):
                vectors[i] = fresh[j]
                conn.execute(
                    "INSERT OR REPLACE INTO emb_cache(text_hash,model,vector,ts) "
                    "VALUES(?,?,?,?)",
                    (self._hash(texts[i]), self.model_name, fresh[j].tobytes(), now),
                )
            conn.commit()
        return np.vstack(vectors)  # type: ignore[arg-type]

    def encode_one(self, text: str) -> Optional[np.ndarray]:
        out = self.encode([text])
        return out[0] if out is not None else None
