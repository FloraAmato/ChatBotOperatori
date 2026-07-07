"""Test end-to-end della pipeline sui documenti fittizi (criteri §15)."""

from __future__ import annotations

import asyncio


def _ask(pipeline, memory, q: str):
    return asyncio.run(pipeline.answer(q, memory))


def test_answer_has_citation_with_working_link(env, pipeline, fresh_memory):
    r = _ask(pipeline, fresh_memory, "Qual è la procedura di accensione della DWALU?")
    assert not r.out_of_kb
    assert "Fonte:" in r.answer
    # citazione XML: techName e infoName ricavati da dmCode/assyCode/infoCode
    assert "techName: DWALU" in r.answer
    assert "infoName: Procedura di accensione" in r.answer
    assert "assyCode: 00" in r.answer and "infoCode: 131" in r.answer
    assert "/viewer/xml/" in r.answer  # link apribile nel viewer locale


def test_warning_reported_integrally(env, pipeline, fresh_memory):
    r = _ask(pipeline, fresh_memory, "Come si accende la DWALU?")
    # il WARNING del manuale compare integro nella risposta
    assert "alimentare l'unità con acqua presente" in r.answer


def test_pdf_citation_with_page(env, pipeline, fresh_memory):
    r = _ask(pipeline, fresh_memory,
             "Come si accende la stazione di ricarica SR-20?")
    assert not r.out_of_kb
    assert "pag. 3" in r.answer
    assert "#page=3" in r.answer
    assert "«Automotive – Stazione Ricarica SR20»" in r.answer


def test_out_of_kb_declared(env, pipeline, fresh_memory):
    r = _ask(pipeline, fresh_memory, "Qual è la capitale della Francia?")
    assert r.out_of_kb
    assert "non ho trovato informazioni" in r.answer
    # suggerisce le voci pertinenti dal sommario dei documenti indicizzati
    assert "DWALU" in r.answer or "SR20" in r.answer


def test_maintenance_lookup_exact_list(env, pipeline, fresh_memory):
    r = _ask(pipeline, fresh_memory, "Mi dici le manutenzioni associate a DWALU?")
    assert "Pulizia del sensore SC-1" in r.answer
    assert "Sostituzione del sensore SC-1" in r.answer
    # non elenca le procedure NON manutentive
    assert "Procedura di accensione**" not in r.answer
    # lookup strutturato sotto l'obiettivo di latenza (1 s)
    assert r.timings.get("t_total", 99) < 1.0


def test_anaphoric_followup(env, pipeline, fresh_memory):
    r1 = _ask(pipeline, fresh_memory, "Qual è la procedura di accensione della DWALU?")
    assert "DWALU" in r1.answer
    r2 = _ask(pipeline, fresh_memory, "e come si spegne?")
    assert not r2.out_of_kb
    assert "Procedura di spegnimento" in r2.answer
    assert "DWALU" in r2.answer


def test_memory_persists_across_sessions(env, pipeline):
    import uuid

    from docmentor.memory.conversation import ConversationMemory

    sid = f"persist-{uuid.uuid4().hex[:6]}"
    mem = ConversationMemory.load(sid)
    _ask(pipeline, mem, "Qual è la procedura di accensione della DWALU?")
    # nuova istanza della stessa sessione: cronologia ed entità ripristinate
    mem2 = ConversationMemory.load(sid)
    assert mem2.turns
    assert mem2.current_entity == "DWALU"


def test_timings_recorded(env, pipeline, fresh_memory):
    from docmentor.storage import db

    _ask(pipeline, fresh_memory, "Come si spegne la DWALU?")
    stats = db.timing_stats()
    assert "t_total" in stats and stats["t_total"]["n"] >= 1
    assert "t_routing" in stats
