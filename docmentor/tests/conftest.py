"""Ambiente di test isolato: configurazione, storage e manuali fittizi in
una directory temporanea. Nessun test tocca i manuali o il DB reali.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

PACKAGE_DIR = Path(__file__).resolve().parent.parent


def _reset_singletons() -> None:
    from docmentor import settings, textutils
    from docmentor.retrieval import hybrid_search
    from docmentor.retrieval.embedder import Embedder
    from docmentor.storage import db

    settings.reset_caches()
    textutils.synonym_map.cache_clear()
    db.reset_connection()
    hybrid_search.reset_store()
    Embedder._instance = None


@pytest.fixture(scope="session")
def env(tmp_path_factory, monkeypatch_session=None):
    """Config + manuali fittizi + ingestion, una volta per sessione."""
    base = tmp_path_factory.mktemp("docmentor-env")
    config_dir = base / "config"
    config_dir.mkdir()
    manuals = base / "manuali"
    storage = base / "storage"

    (config_dir / "config.yaml").write_text(f"""
llm:
  backend: extractive
  small_model: ""
  warmup_on_start: false
embeddings:
  enabled: false
retrieval:
  top_k_per_agent: 8
  final_top_k: 6
agents:
  max_parallel_subagents: 3
  agent_timeout_s: 5.0
verification:
  mode: append
  sentence_coverage_threshold: 0.45
  min_grounded_ratio: 0.30
ingestion:
  chunk_max_chars: 3500
  chunk_overlap_chars: 250
  parallel_workers: 2
latency_targets:
  first_token_s: 3.0
  p50_total_s: 10.0
  structured_lookup_s: 1.0
paths:
  storage_dir: {storage}
  manuals_dir: {manuals}
  ui_dir: {PACKAGE_DIR / 'ui'}
""", encoding="utf-8")
    # sinonimi e mappa infoCode: quelli reali del progetto
    for name in ("synonyms.yaml", "infocode_map.yaml"):
        shutil.copy(PACKAGE_DIR / "config" / name, config_dir / name)
    (config_dir / "sources.yaml").write_text("sources: []\n", encoding="utf-8")

    import os

    old = os.environ.get("DOCMENTOR_CONFIG_DIR")
    os.environ["DOCMENTOR_CONFIG_DIR"] = str(config_dir)
    _reset_singletons()

    from docmentor.tests.fixtures.generate_fixtures import generate

    generate(manuals)

    from docmentor.ingestion.indexer import ingest

    report = ingest()
    assert not report.errors, report.errors

    yield {"base": base, "config_dir": config_dir, "manuals": manuals,
           "ingest_report": report}

    if old is None:
        os.environ.pop("DOCMENTOR_CONFIG_DIR", None)
    else:
        os.environ["DOCMENTOR_CONFIG_DIR"] = old
    _reset_singletons()


@pytest.fixture()
def pipeline(env):
    from docmentor.pipeline import ChatPipeline

    return ChatPipeline()


@pytest.fixture()
def fresh_memory(env):
    import uuid

    from docmentor.memory.conversation import ConversationMemory

    return ConversationMemory.load(f"test-{uuid.uuid4().hex[:8]}")
