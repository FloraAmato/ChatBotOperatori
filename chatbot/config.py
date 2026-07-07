"""Configurazione centrale del chatbot.

Tutti i parametri possono essere sovrascritti da variabili d'ambiente,
in modo da non dover modificare il codice per cambiare modello o percorsi.
"""

from __future__ import annotations

import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Percorsi
# ---------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent.parent
DOCUMENTS_DIR = Path(os.environ.get("CHATBOT_DOCUMENTS_DIR", ROOT_DIR / "documents"))
INDEX_DIR = Path(os.environ.get("CHATBOT_INDEX_DIR", ROOT_DIR / "index"))

# ---------------------------------------------------------------------------
# Motore LLM locale (nessuna API esterna!)
# ---------------------------------------------------------------------------
# Backend: "ollama" (default) oppure "llamacpp"
LLM_BACKEND = os.environ.get("CHATBOT_LLM_BACKEND", "ollama")

# Ollama gira in locale su http://localhost:11434 — non è una API esterna.
OLLAMA_URL = os.environ.get("CHATBOT_OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.environ.get("CHATBOT_OLLAMA_MODEL", "llama3.1:8b")

# Per llama-cpp-python: percorso del file GGUF locale.
LLAMACPP_MODEL_PATH = os.environ.get("CHATBOT_LLAMACPP_MODEL", "")
LLAMACPP_CTX = int(os.environ.get("CHATBOT_LLAMACPP_CTX", "8192"))

# Parametri di generazione: temperatura bassa = risposte fedeli ai manuali.
LLM_TEMPERATURE = float(os.environ.get("CHATBOT_TEMPERATURE", "0.2"))
LLM_MAX_TOKENS = int(os.environ.get("CHATBOT_MAX_TOKENS", "1024"))

# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------
# Numero di sezioni dei manuali passate al modello come contesto.
RETRIEVAL_TOP_K = int(os.environ.get("CHATBOT_TOP_K", "5"))

# Sotto questa soglia di similarità la risposta è considerata NON coperta
# dai manuali e il chatbot deve avvertire l'utente.
RETRIEVAL_MIN_SCORE = float(os.environ.get("CHATBOT_MIN_SCORE", "0.35"))

# Embeddings locali opzionali (sentence-transformers). Se il pacchetto non
# è installato si usa automaticamente BM25 puro Python (sempre offline).
EMBEDDING_MODEL = os.environ.get(
    "CHATBOT_EMBEDDING_MODEL", "paraphrase-multilingual-MiniLM-L12-v2"
)

# Dimensione massima (in caratteri) di un singolo chunk dell'indice.
CHUNK_MAX_CHARS = int(os.environ.get("CHATBOT_CHUNK_MAX_CHARS", "4000"))
CHUNK_OVERLAP_CHARS = int(os.environ.get("CHATBOT_CHUNK_OVERLAP", "300"))

# ---------------------------------------------------------------------------
# Memoria conversazionale
# ---------------------------------------------------------------------------
MEMORY_MAX_TURNS = int(os.environ.get("CHATBOT_MEMORY_TURNS", "6"))
