"""Costruzione dell'indice della base di conoscenza.

Legge tutti i manuali PDF e XML dalla cartella ``documents/`` e produce
l'indice persistente in ``index/``. Va rieseguito ogni volta che si
aggiungono o aggiornano manuali:

    python -m chatbot ingest
"""

from __future__ import annotations

from pathlib import Path
from typing import List

from . import config
from .documents import DocChunk
from .pdf_loader import load_pdf
from .xml_loader import load_xml
from .retriever import KnowledgeBase


def collect_chunks(documents_dir: Path) -> List[DocChunk]:
    chunks: List[DocChunk] = []
    files = sorted(documents_dir.rglob("*"))
    if not files:
        raise FileNotFoundError(
            f"Nessun manuale trovato in {documents_dir}. "
            "Copia i PDF/XML nella cartella e riprova."
        )
    for path in files:
        suffix = path.suffix.lower()
        if suffix == ".pdf":
            print(f"  • PDF  {path.name} ...", flush=True)
            chunks.extend(load_pdf(path))
        elif suffix == ".xml":
            print(f"  • XML  {path.name} ...", flush=True)
            chunks.extend(load_xml(path))
    for i, c in enumerate(chunks):
        c.chunk_id = i
    return chunks


def build_index(documents_dir: Path | None = None, index_dir: Path | None = None) -> KnowledgeBase:
    documents_dir = documents_dir or config.DOCUMENTS_DIR
    index_dir = index_dir or config.INDEX_DIR
    print(f"Lettura manuali da {documents_dir} ...")
    chunks = collect_chunks(documents_dir)
    print(f"Estratte {len(chunks)} sezioni dai manuali.")
    kb = KnowledgeBase(chunks)
    print("Calcolo embeddings locali (se sentence-transformers è installato)...")
    if kb.build_embeddings():
        print("Embeddings calcolati.")
    else:
        print("sentence-transformers non disponibile: uso solo BM25 (offline).")
    kb.save(index_dir)
    print(f"Indice salvato in {index_dir}.")
    return kb


def load_or_build() -> KnowledgeBase:
    try:
        return KnowledgeBase.load(config.INDEX_DIR)
    except FileNotFoundError:
        return build_index()
