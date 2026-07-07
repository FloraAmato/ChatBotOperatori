"""Test di orchestratore (intenti, entità, anafore) e lookup strutturato."""

from __future__ import annotations

from docmentor.agents.orchestrator import Orchestrator
from docmentor.memory.conversation import ConversationMemory


def _mem(env, entity: str = "", macro: str = "") -> ConversationMemory:
    import uuid

    mem = ConversationMemory.load(f"router-{uuid.uuid4().hex[:6]}")
    mem.current_entity = entity
    mem.current_macroarea = macro
    return mem


def test_intents(env):
    o = Orchestrator()
    assert o.classify_intent("Qual è la procedura di accensione?") == "accensione"
    assert o.classify_intent("come si spegne?") == "spegnimento"
    assert o.classify_intent("come si manutiene?") == "manutenzione"
    assert o.classify_intent("come si scollega il connettore?") == "disconnessione"
    assert o.classify_intent("mi dici le manutenzioni associate a DWALU?") == "elenco_procedure"


def test_entities_and_codes(env):
    o = Orchestrator()
    entities, codes = o.extract_entities("le manutenzioni associate a DWALU")
    assert "DWALU" in entities or "DWALU" in codes
    # word boundary: "unit" non deve emergere da "unità"
    entities, _ = o.extract_entities("procedura dell'unità di prova")
    assert all(e.lower() != "unit" for e in entities)


def test_anaphora_resolution(env):
    o = Orchestrator()
    mem = _mem(env)
    d1 = o.route("Qual è la procedura di accensione della DWALU?", mem)
    assert d1.intent == "accensione"
    assert any("DWALU" in e for e in d1.entities + d1.codes)
    mem.add_turn("Qual è la procedura di accensione della DWALU?", "ok",
                 entity="DWALU", macroarea="Aviazione")
    d2 = o.route("e come si spegne?", mem)
    assert d2.intent == "spegnimento"
    assert "DWALU" in d2.resolved_query  # anafora risolta con l'entità corrente


def test_structured_lookup_maintenance_only(env):
    """«manutenzioni associate a DWALU» -> SOLO i data module di manutenzione
    (infoCode 2xx/9xx), senza voci inventate."""
    o = Orchestrator()
    mem = _mem(env)
    d = o.route("Mi dici le manutenzioni associate a DWALU?", mem)
    assert d.structured_lookup
    rows = o.structured_lookup(d)
    infonames = sorted(r["infoname"] for r in rows)
    assert infonames == ["Pulizia del sensore SC-1", "Sostituzione del sensore SC-1"]
    # tutte le voci esistono nel lookup con infoCode manutentivo
    assert all(r["infocode"].startswith(("2", "9")) for r in rows)


def test_structured_lookup_unknown_code(env):
    o = Orchestrator()
    d = o.route("Mi dici le manutenzioni associate a ZZZZZ?", _mem(env))
    assert d.structured_lookup
    assert o.structured_lookup(d) == []
