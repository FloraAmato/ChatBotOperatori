"""Test del retrieval ibrido: pre-filtri, codici esatti, cache."""

from __future__ import annotations

from docmentor.retrieval import cache
from docmentor.retrieval.hybrid_search import hybrid_search


def test_lexical_finds_exact_code(env):
    res = hybrid_search("DWALU", "Aviazione", {}, 5)
    assert res
    assert all(c.macroarea == "Aviazione" for c, _ in res)
    assert any("DWALU" in c.techname or "DWALU" in c.text for c, _ in res)


def test_prefilter_restricts_section(env):
    res = hybrid_search("accensione DWALU", "Aviazione",
                        {"tipo_procedura": "operazione"}, 5)
    assert res
    assert all(c.tipo_procedura == "operazione" for c, _ in res)
    assert any("accensione" in c.infoname.lower() for c, _ in res)


def test_prefilter_empty_set_short_circuits(env):
    res = hybrid_search("accensione", "Aviazione",
                        {"macroarea": "Inesistente"}, 5)
    assert res == []


def test_synonym_expansion(env):
    """"avviamento" deve trovare la procedura di *accensione*."""
    res = hybrid_search("procedura di avviamento", "Aviazione", {}, 5)
    assert any("accensione" in (c.infoname or c.section).lower() for c, _ in res)


def test_retrieval_cache_roundtrip(env):
    filters = {"macroarea": "Aviazione"}
    cache.put_retrieval("query di prova", filters, "Aviazione", [1, 2, 3])
    assert cache.get_retrieval("query di prova", filters, "Aviazione") == [1, 2, 3]
    # normalizzazione: maiuscole/spazi non contano
    assert cache.get_retrieval("  Query DI PROVA ", filters, "Aviazione") == [1, 2, 3]


def test_answer_cache_invalidated_by_corpus_version(env):
    from docmentor.storage import db

    cache.put_answer("domanda x", None, "risposta x", [1])
    assert cache.get_answer("domanda x", None) is not None
    db.bump_corpus_version()
    assert cache.get_answer("domanda x", None) is None
