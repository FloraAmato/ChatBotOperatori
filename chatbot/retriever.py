"""Ricerca nella base di conoscenza: BM25 (sempre disponibile, offline)
più embeddings locali opzionali (sentence-transformers).

Tutto avviene in locale: nessun dato lascia la macchina.
"""

from __future__ import annotations

import json
import math
import pickle
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from . import config
from .documents import DocChunk

# ---------------------------------------------------------------------------
# Tokenizzazione e normalizzazione per l'italiano tecnico
# ---------------------------------------------------------------------------
_TOKEN_RE = re.compile(r"[a-z0-9]+")

_STOPWORDS = {
    "il", "lo", "la", "i", "gli", "le", "un", "una", "uno", "di", "a", "da",
    "in", "con", "su", "per", "tra", "fra", "e", "o", "che", "come", "si",
    "mi", "ti", "ci", "vi", "del", "della", "dello", "dei", "degli", "delle",
    "al", "alla", "allo", "ai", "agli", "alle", "dal", "dalla", "nel",
    "nella", "sul", "sulla", "è", "sono", "quale", "quali", "cosa", "cos",
    "qual", "dice", "dici", "dimmi", "puoi", "essere", "viene", "va", "se",
    "non", "più", "questo", "questa", "ed", "ad",
}

# Suffissi italiani più comuni, dal più lungo al più corto: uno stemming
# leggero sufficiente ad avvicinare "accensione" ad "accensioni" ecc.
_SUFFIXES = [
    "azioni", "azione", "amento", "amenti", "imento", "imenti",
    "atrice", "mente", "sione", "sioni", "zione", "zioni", "ativo",
    "abile", "ibile", "anza", "enza", "ando", "endo", "iamo", "iate",
    "are", "ere", "ire", "ato", "ata", "ati", "ate", "uto", "uta",
    "ito", "ita", "iti", "ite", "ano", "ono", "one", "oni",
    "i", "e", "o", "a",
]

# Sinonimi di dominio: ogni gruppo contiene le forme con cui operatori e
# manutentori esprimono la stessa operazione. In fase di query ogni token
# viene espanso con il proprio gruppo, così "come si accende?" trova anche
# "procedura di accensione".
_SYNONYM_GROUPS = [
    {"accensione", "accendere", "accende", "accensioni", "avvio", "avviare",
     "avviamento", "power", "on", "attivazione", "attivare"},
    {"spegnimento", "spegnere", "spegne", "arresto", "arrestare", "off",
     "shutdown", "disattivazione", "disattivare"},
    {"manutenzione", "manutenzioni", "manutentiva", "manutentive",
     "manutentivo", "manutiene", "manutenere", "mantenere", "mantenimento",
     "sostituzione", "sostituire", "riparazione", "ispezione"},
    {"installazione", "installare", "installa", "istallazione", "istallare",
     "montaggio", "montare"},
    {"rimozione", "rimuovere", "smontaggio", "smontare"},
    {"apertura", "aprire", "apre"},
    {"chiusura", "chiudere", "chiude"},
    {"connessione", "connettere", "collegamento", "collegare", "connessioni",
     "cablaggio"},
    {"disconnessione", "disconnettere", "scollegamento", "scollegare"},
    {"procedura", "procedure", "operazione", "operazioni", "istruzione",
     "istruzioni", "passi"},
    {"composizione", "composto", "componenti", "struttura", "architettura"},
    {"funzioni", "funzione", "capacita", "fare"},
]


def _strip_accents(s: str) -> str:
    return "".join(
        c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn"
    )


def _stem(token: str) -> str:
    if len(token) <= 4 or token.isdigit():
        return token
    for suf in _SUFFIXES:
        if token.endswith(suf) and len(token) - len(suf) >= 3:
            return token[: -len(suf)]
    return token


def tokenize(text: str) -> List[str]:
    text = _strip_accents(text.lower())
    return [
        _stem(t)
        for t in _TOKEN_RE.findall(text)
        if t not in _STOPWORDS and len(t) > 1
    ]


# Mappa forma-stemmata -> gruppo di stems sinonimi (per l'espansione query).
_SYNONYMS: Dict[str, set] = {}
for group in _SYNONYM_GROUPS:
    stems = {_stem(_strip_accents(w)) for w in group}
    for s in stems:
        _SYNONYMS.setdefault(s, set()).update(stems)


def expand_query_tokens(tokens: List[str]) -> List[str]:
    out = list(tokens)
    for t in tokens:
        out.extend(s for s in _SYNONYMS.get(t, ()) if s not in out)
    return out


# ---------------------------------------------------------------------------
# BM25
# ---------------------------------------------------------------------------
class BM25Index:
    K1 = 1.5
    B = 0.75

    def __init__(self, docs_tokens: List[List[str]]):
        self.doc_freqs: List[Counter] = [Counter(toks) for toks in docs_tokens]
        self.doc_lens = [len(toks) for toks in docs_tokens]
        self.avg_len = (sum(self.doc_lens) / len(self.doc_lens)) if self.doc_lens else 0.0
        self.df: Counter = Counter()
        for freqs in self.doc_freqs:
            self.df.update(freqs.keys())
        self.n_docs = len(docs_tokens)

    def _idf(self, term: str) -> float:
        df = self.df.get(term, 0)
        if df == 0:
            return 0.0
        return math.log(1 + (self.n_docs - df + 0.5) / (df + 0.5))

    def scores(self, query_tokens: List[str]) -> List[float]:
        scores = [0.0] * self.n_docs
        for term in query_tokens:
            idf = self._idf(term)
            if idf == 0.0:
                continue
            for i, freqs in enumerate(self.doc_freqs):
                tf = freqs.get(term, 0)
                if tf == 0:
                    continue
                denom = tf + self.K1 * (
                    1 - self.B + self.B * self.doc_lens[i] / (self.avg_len or 1)
                )
                scores[i] += idf * tf * (self.K1 + 1) / denom
        return scores


# ---------------------------------------------------------------------------
# Embeddings locali opzionali
# ---------------------------------------------------------------------------
def _try_load_embedder():
    try:
        from sentence_transformers import SentenceTransformer  # type: ignore

        return SentenceTransformer(config.EMBEDDING_MODEL)
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Indice persistente
# ---------------------------------------------------------------------------
class KnowledgeBase:
    """Indice della base di conoscenza, costruito da `indexer.py`."""

    def __init__(self, chunks: List[DocChunk]):
        self.chunks = chunks
        self._tokens = [
            tokenize(f"{c.doc_name} {c.title} {c.dmc} {c.text}") for c in chunks
        ]
        self.bm25 = BM25Index(self._tokens)
        self.embeddings = None  # matrice (n_chunks x dim), se disponibile
        self._embedder = None

    # -- persistenza --------------------------------------------------
    def save(self, index_dir: Path) -> None:
        index_dir.mkdir(parents=True, exist_ok=True)
        with open(index_dir / "chunks.json", "w", encoding="utf-8") as f:
            json.dump([c.to_dict() for c in self.chunks], f, ensure_ascii=False)
        if self.embeddings is not None:
            with open(index_dir / "embeddings.pkl", "wb") as f:
                pickle.dump(self.embeddings, f)

    @staticmethod
    def load(index_dir: Path) -> "KnowledgeBase":
        with open(index_dir / "chunks.json", encoding="utf-8") as f:
            chunks = [DocChunk.from_dict(d) for d in json.load(f)]
        kb = KnowledgeBase(chunks)
        emb_file = index_dir / "embeddings.pkl"
        if emb_file.exists():
            try:
                with open(emb_file, "rb") as f:
                    kb.embeddings = pickle.load(f)
            except Exception:
                kb.embeddings = None
        return kb

    # -- costruzione embeddings (opzionale) ---------------------------
    def build_embeddings(self) -> bool:
        embedder = _try_load_embedder()
        if embedder is None:
            return False
        texts = [f"{c.title}\n{c.text}"[:2000] for c in self.chunks]
        self.embeddings = embedder.encode(
            texts, normalize_embeddings=True, show_progress_bar=True
        )
        self._embedder = embedder
        return True

    # -- ricerca -------------------------------------------------------
    def search(self, query: str, top_k: Optional[int] = None) -> List[Tuple[DocChunk, float]]:
        """Ritorna i chunk più pertinenti con punteggio normalizzato 0..1."""
        top_k = top_k or config.RETRIEVAL_TOP_K
        q_tokens = expand_query_tokens(tokenize(query))
        bm25_scores = self.bm25.scores(q_tokens)
        max_bm25 = max(bm25_scores) if bm25_scores else 0.0
        norm = [s / max_bm25 if max_bm25 > 0 else 0.0 for s in bm25_scores]

        # combinazione con gli embeddings, se disponibili
        if self.embeddings is not None:
            if self._embedder is None:
                self._embedder = _try_load_embedder()
            if self._embedder is not None:
                q_emb = self._embedder.encode([query], normalize_embeddings=True)[0]
                sims = self.embeddings @ q_emb  # coseno (vettori normalizzati)
                norm = [0.5 * n + 0.5 * max(float(s), 0.0) for n, s in zip(norm, sims)]

        # se BM25 non ha trovato nulla, il punteggio resta 0 -> "fuori manuale"
        if max_bm25 == 0.0 and self.embeddings is None:
            return []

        ranked = sorted(enumerate(norm), key=lambda x: x[1], reverse=True)[:top_k]
        return [(self.chunks[i], s) for i, s in ranked if s > 0.0]

    def confidence(self, query: str, results: List[Tuple[DocChunk, float]]) -> float:
        """Stima 0..1 di quanto la domanda sia coperta dai manuali.

        Misura la frazione dei termini informativi della domanda (quelli
        presenti nel vocabolario dell'indice, considerando i sinonimi di
        dominio) che compaiono davvero nei chunk recuperati. Un valore
        basso indica che la risposta NON è nella base di conoscenza.
        """
        if not results:
            return 0.0
        q_tokens = set(tokenize(query))
        if not q_tokens:
            return 0.0
        found_tokens: set = set()
        for chunk, _ in results[:3]:
            found_tokens.update(tokenize(f"{chunk.doc_name} {chunk.title} {chunk.text}"))
        covered = 0
        for t in q_tokens:
            variants = {t} | _SYNONYMS.get(t, set())
            if variants & found_tokens:
                covered += 1
        return covered / len(q_tokens)
