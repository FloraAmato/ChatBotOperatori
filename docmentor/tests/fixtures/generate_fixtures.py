"""Genera i documenti FITTIZI usati da test e demo end-to-end:

* un manuale PDF (macroarea Automotive): «Stazione di Ricarica SR-20»;
* data module XML S1000D (macroarea Aviazione) per l'unità fittizia
  DWALU (Drain Water Alarm Unit): descrizione, accensione, spegnimento e
  due manutenzioni (una in formato standard, una nella variante legacy
  con tag autonomi <dmcode>/<assycode>/<infocode>).

Uso come script:  python -m docmentor.tests.fixtures.generate_fixtures DIR
"""

from __future__ import annotations

import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# XML S1000D — formato standard (attributi di <dmCode/>)
# ---------------------------------------------------------------------------
_XML_STANDARD = """<?xml version="1.0" encoding="UTF-8"?>
<dmodule>
  <identAndStatusSection>
    <dmAddress>
      <dmIdent>
        <dmCode modelIdentCode="DWALU" systemDiffCode="A" systemCode="D10"
                subSystemCode="1" subSubSystemCode="0" assyCode="{assy}"
                disassyCode="{disassy}" disassyCodeVariant="A"
                infoCode="{info}" infoCodeVariant="A" itemLocationCode="A"/>
      </dmIdent>
      <dmAddressItems>
        <dmTitle>
          <techName>{tech}</techName>
          <infoName>{infoname}</infoName>
        </dmTitle>
      </dmAddressItems>
    </dmAddress>
  </identAndStatusSection>
  <content>
    {content}
  </content>
</dmodule>
"""

_DWALU_DESCRIZIONE = _XML_STANDARD.format(
    assy="00", disassy="00", info="040", tech="DWALU",
    infoname="Descrizione generale",
    content="""
    <description>
      <levelledPara><title>Funzione dell'unità</title>
        <para>La Drain Water Alarm Unit (DWALU) è l'unità di allarme che
        monitora l'accumulo di acqua di drenaggio nel vano avionica del
        velivolo. È composta dal sensore capacitivo SC-1, dalla centralina
        di allarme CA-2 e dall'indicatore luminoso in cabina IL-3.</para>
      </levelledPara>
      <levelledPara><title>Interfacce</title>
        <para>La DWALU è alimentata a 28 Vdc dalla barra essenziale e
        comunica con il sistema di manutenzione centralizzato tramite bus
        ARINC 429.</para>
      </levelledPara>
    </description>
    """,
)

_DWALU_ACCENSIONE = _XML_STANDARD.format(
    assy="00", disassy="00", info="131", tech="DWALU",
    infoname="Procedura di accensione",
    content="""
    <procedure>
      <preliminaryRqmts>
        <reqCondGroup><reqCond>Interruttore generale avionica su OFF</reqCond>
        <reqCond>Batteria di bordo carica oltre il 50%</reqCond></reqCondGroup>
      </preliminaryRqmts>
      <mainProcedure>
        <proceduralStep>
          <warning><para>Prima di alimentare la DWALU verificare che il vano
          avionica sia asciutto: alimentare l'unità con acqua presente sul
          fondo del vano può danneggiare il sensore SC-1 e generare falsi
          allarmi.</para></warning>
          <para>Portare l'interruttore DWALU sul pannello superiore in
          posizione ON.</para>
        </proceduralStep>
        <proceduralStep><para>Attendere il completamento dell'autotest:
        l'indicatore IL-3 lampeggia per circa 5 secondi.</para></proceduralStep>
        <proceduralStep>
          <note><para>Se l'indicatore IL-3 resta acceso fisso, l'autotest ha
          rilevato un'anomalia: consultare la procedura di individuazione
          guasti della DWALU.</para></note>
          <para>Verificare che l'indicatore IL-3 si spenga: l'unità è
          operativa.</para>
        </proceduralStep>
      </mainProcedure>
    </procedure>
    """,
)

_DWALU_SPEGNIMENTO = _XML_STANDARD.format(
    assy="00", disassy="00", info="132", tech="DWALU",
    infoname="Procedura di spegnimento",
    content="""
    <procedure>
      <mainProcedure>
        <proceduralStep><para>Verificare che non siano presenti allarmi
        attivi sull'indicatore IL-3.</para></proceduralStep>
        <proceduralStep><para>Portare l'interruttore DWALU sul pannello
        superiore in posizione OFF.</para></proceduralStep>
        <proceduralStep><para>Annotare lo spegnimento nel registro di
        cabina.</para></proceduralStep>
      </mainProcedure>
    </procedure>
    """,
)

_DWALU_PULIZIA = _XML_STANDARD.format(
    assy="10", disassy="01", info="258", tech="DWALU",
    infoname="Pulizia del sensore SC-1",
    content="""
    <procedure>
      <preliminaryRqmts>
        <reqCondGroup><reqCond>DWALU spenta da almeno 2 minuti</reqCond></reqCondGroup>
      </preliminaryRqmts>
      <mainProcedure>
        <proceduralStep>
          <caution><para>Non usare solventi sul sensore capacitivo SC-1:
          impiegare esclusivamente un panno umido e detergente neutro.</para></caution>
          <para>Rimuovere il coperchio di protezione del sensore SC-1
          svitando le due viti a testa zigrinata.</para>
        </proceduralStep>
        <proceduralStep><para>Pulire l'elemento sensibile con panno umido e
        detergente neutro, quindi asciugare.</para></proceduralStep>
        <proceduralStep><para>Rimontare il coperchio e serrare a mano le due
        viti.</para></proceduralStep>
      </mainProcedure>
    </procedure>
    """,
)

# Variante legacy: tag autonomi <dmcode>, <assycode>, <infocode>
_DWALU_SOSTITUZIONE_LEGACY = """<?xml version="1.0" encoding="UTF-8"?>
<dmodule>
  <dmaddres>
    <dmcode>DWALU-A-D10-10-02A-921A-A</dmcode>
    <assycode>10</assycode>
    <infocode>921</infocode>
    <dmtitle><techname>DWALU</techname>
    <infoname>Sostituzione del sensore SC-1</infoname></dmtitle>
  </dmaddres>
  <content>
    <procedure>
      <mainProcedure>
        <proceduralStep>
          <warning><para>Scollegare l'alimentazione 28 Vdc della DWALU prima
          di scollegare il connettore J1: tensione presente sui contatti.</para></warning>
          <para>Scollegare il connettore J1 dal sensore SC-1.</para>
        </proceduralStep>
        <proceduralStep><para>Rimuovere le quattro viti di fissaggio e
        sostituire il sensore SC-1 con il ricambio P/N DW-SC1-002.</para></proceduralStep>
        <proceduralStep><para>Ricollegare il connettore J1 e serrare le viti
        alla coppia di 2,5 Nm.</para></proceduralStep>
      </mainProcedure>
    </procedure>
  </content>
</dmodule>
"""

# ---------------------------------------------------------------------------
# PDF fittizio (Automotive): Stazione di Ricarica SR-20
# ---------------------------------------------------------------------------
_PDF_PAGES = [
    # frontespizio (l'identità è dedotta da APPLICABILE A / DELLA DITTA)
    """MANUALE TECNICO
Officina
APPLICABILE A Officina Autorizzata
AUTOMOTIVE
STAZIONE DI RICARICA SR-20
DELLA DITTA ESEMPIO S.P.A.
EDIZIONE 1 GENNAIO 2026""",
    """1.1 - SR-20 / STAZIONE DI RICARICA - Descrizione generale
SR20AAAA-A-C10-00-0000-00AA-040A-A ver. 001 Emissione 2026-01-01
La stazione di ricarica SR-20 permette la ricarica in corrente continua dei
veicoli elettrici fino a 150 kW. È composta dal modulo di potenza MP-1, dal
cavo di ricarica con connettore CCS2 e dal pannello operatore PO-4.""",
    """2.1 - SR-20 / STAZIONE DI RICARICA - Procedura di accensione
SR20AAAA-A-C10-00-0000-00AA-131A-A ver. 001 Emissione 2026-01-01
PERICOLO
La stazione SR-20 opera a tensioni fino a 1000 Vdc che possono provocare
la morte. Prima dell'accensione verificare l'integrita del cavo e del
connettore CCS2.
Per accendere la stazione SR-20 procedere come segue:
1. Portare il sezionatore generale QS1 in posizione ON.
2. Attendere il completamento dell'autodiagnosi sul pannello PO-4.
3. Verificare che la spia verde READY sia accesa.""",
    """2.2 - SR-20 / STAZIONE DI RICARICA - Procedura di spegnimento
SR20AAAA-A-C10-00-0000-00AA-132A-A ver. 001 Emissione 2026-01-01
Per spegnere la stazione SR-20 procedere come segue:
1. Verificare che nessuna sessione di ricarica sia in corso sul pannello PO-4.
2. Portare il sezionatore generale QS1 in posizione OFF.
3. Riporre il cavo di ricarica nell'apposito supporto.""",
    """6.1 - SR-20 / MODULO DI POTENZA MP-1 / FILTRO ARIA - Sostituzione
SR20AAAA-A-C10-10-0000-00AA-921A-A ver. 001 Emissione 2026-01-01
ATTENZIONE
Eseguire la sostituzione solo con stazione spenta e sezionatore QS1
bloccato con lucchetto.
Durata Procedura: 0,25 ora/e
1. Aprire lo sportello laterale del modulo MP-1 con la chiave di servizio.
2. Estrarre il filtro aria esausto dalle guide.
3. Inserire il filtro nuovo P/N SR-FA-020 rispettando il verso della freccia.
4. Richiudere lo sportello laterale.""",
]


def make_pdf(path: Path) -> None:
    import fitz  # PyMuPDF

    doc = fitz.open()
    for text in _PDF_PAGES:
        page = doc.new_page()
        page.insert_textbox(fitz.Rect(54, 54, 560, 780), text, fontsize=10)
    doc.save(str(path))
    doc.close()


def generate(base_dir: Path) -> dict:
    """Scrive i documenti fittizi in <base_dir>/{Aviazione,Automotive}."""
    avia = base_dir / "Aviazione"
    auto = base_dir / "Automotive"
    avia.mkdir(parents=True, exist_ok=True)
    auto.mkdir(parents=True, exist_ok=True)

    files = {
        avia / "DMC-DWALU-A-D10-10-00A-040A-A.xml": _DWALU_DESCRIZIONE,
        avia / "DMC-DWALU-A-D10-10-00A-131A-A.xml": _DWALU_ACCENSIONE,
        avia / "DMC-DWALU-A-D10-10-00A-132A-A.xml": _DWALU_SPEGNIMENTO,
        avia / "DMC-DWALU-A-D10-10-01A-258A-A.xml": _DWALU_PULIZIA,
        avia / "DMC-DWALU-A-D10-10-02A-921A-A.xml": _DWALU_SOSTITUZIONE_LEGACY,
    }
    for path, content in files.items():
        path.write_text(content, encoding="utf-8")

    pdf_path = auto / "Stazione_Ricarica_SR20.pdf"
    make_pdf(pdf_path)

    return {"xml": [str(p) for p in files], "pdf": str(pdf_path)}


EXAMPLE_QUERIES = """# Query di collaudo DocMentor (una per riga)
Qual è la procedura di accensione della DWALU?
Come si accende la stazione di ricarica SR-20?
Come si spegne?
Come si manutiene la DWALU?
Mi dici le manutenzioni associate a DWALU?
Come si sostituisce il filtro aria del modulo MP-1?
Come è fatta la DWALU?
Qual è la capitale della Francia?
"""


def main(argv=None) -> None:
    args = argv if argv is not None else sys.argv[1:]
    target = Path(args[0]) if args else Path("docmentor/examples/manuali")
    out = generate(target)
    queries = target.parent / "esempi_query.txt"
    queries.write_text(EXAMPLE_QUERIES, encoding="utf-8")
    print(f"Generati {len(out['xml'])} XML e 1 PDF in {target}")
    print(f"Query di esempio: {queries}")


if __name__ == "__main__":
    main()
