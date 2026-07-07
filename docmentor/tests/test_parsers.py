"""Test dei parser: XML S1000D (standard e legacy), PDF, chunker."""

from __future__ import annotations

from pathlib import Path

from docmentor.ingestion.chunker import chunk_data_module, classify
from docmentor.ingestion.pdf_parser import parse_pdf
from docmentor.ingestion.xml_s1000d_parser import parse_data_module


def test_xml_standard_dmcode_and_titles(env):
    p = env["manuals"] / "Aviazione" / "DMC-DWALU-A-D10-10-00A-131A-A.xml"
    dm = parse_data_module(p)
    assert dm.assycode == "00"
    assert dm.infocode == "131"
    assert dm.techname == "DWALU"
    assert dm.infoname == "Procedura di accensione"
    assert "DWALU" in dm.dmcode


def test_xml_legacy_tags(env):
    p = env["manuals"] / "Aviazione" / "DMC-DWALU-A-D10-10-02A-921A-A.xml"
    dm = parse_data_module(p)
    assert dm.dmcode == "DWALU-A-D10-10-02A-921A-A"
    assert dm.assycode == "10"
    assert dm.infocode == "921"
    assert dm.techname == "DWALU"
    assert dm.infoname == "Sostituzione del sensore SC-1"


def test_xml_warnings_preserved_before_step(env):
    p = env["manuals"] / "Aviazione" / "DMC-DWALU-A-D10-10-00A-131A-A.xml"
    dm = parse_data_module(p)
    kinds = [b.kind for b in dm.blocks]
    assert "sicurezza" in kinds
    i_warn = kinds.index("sicurezza")
    warn = dm.blocks[i_warn]
    # il testo del warning è integrale, non riassunto
    assert "alimentare l'unità con acqua presente" in warn.text
    assert warn.text.startswith("⚠️ WARNING")
    # e precede il passo a cui si riferisce
    step = next(b for b in dm.blocks[i_warn + 1:] if b.kind == "passo")
    assert "posizione ON" in step.text


def test_chunker_glues_warning_to_step(env):
    p = env["manuals"] / "Aviazione" / "DMC-DWALU-A-D10-10-00A-131A-A.xml"
    dm = parse_data_module(p)
    chunks = chunk_data_module(dm, "Aviazione", "DWALU", str(p), dm.dmcode)
    # il warning e il suo passo devono stare nello stesso chunk
    holder = [c for c in chunks if "⚠️ WARNING" in c.text]
    assert holder and "posizione ON" in holder[0].text
    assert holder[0].tipo_procedura == "operazione"
    assert holder[0].techname == "DWALU"


def test_pdf_sections_and_pages(env):
    p = env["manuals"] / "Automotive" / "Stazione_Ricarica_SR20.pdf"
    parsed = parse_pdf(p)
    titles = [s.title for s in parsed.sections]
    assert any("Procedura di accensione" in t for t in titles)
    acc = next(s for s in parsed.sections if "accensione" in s.title)
    assert acc.page_start == 3           # terza pagina del PDF fittizio
    assert acc.infocode == "131"
    assert "QS1" in acc.text
    assert "PERICOLO" in acc.text        # avviso integrale nel testo


def test_classify_infocode_over_title(env):
    assert classify("258", "qualunque titolo") == "manutenzione"
    assert classify("131", "") == "operazione"
    assert classify("", "5.1 - X - Procedura di apertura portelle") == "operazione"
    assert classify("", "6.3 - X / Y - Sostituzione") == "manutenzione"
