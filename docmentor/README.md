# DocMentor — Piattaforma chatbot RAG multi-agente locale per manuali tecnici

Assistente per **operatori e manutentori** (aviazione e automotive) sulle
operazioni di installazione, apertura, chiusura, connessione,
disconnessione, accensione, spegnimento e manutenzione. Risponde **sempre in
italiano**, con **tono da docente**, **esclusivamente** sulla base dei manuali
caricati (PDF e XML S1000D), **citando ogni fonte con link** che apre il
documento nel punto esatto. Funziona **100% in locale** (air-gapped): LLM di
famiglia Llama via Ollama/llama.cpp, embedding locali, indici locali,
**nessuna chiamata di rete a runtime** (verificato da un test automatico).

---

## 1. Architettura e scelte (con i compromessi)

```
Utente ──▶ ORCHESTRATORE (router deterministico + memoria conversazionale)
              │  intento, macroarea, entità, anafore risolte
              ▼
        AGENTE DOCUMENTALE (uno per macroarea, configurabile per manuale)
              │  attiva in PARALLELO (asyncio) max 3 sotto-agenti, timeout 5s
              ├──▶ «Operazione»                 (infoCode 1xx)
              ├──▶ «Installazione/Connessione»  (7xx, 8xx)
              ├──▶ «Rimozione/Disconnessione»   (5xx)
              ├──▶ «Manutenzione/Ispezioni»     (2xx, 3xx, 6xx, 9xx)
              └──▶ «Descrizione/Guasti»         (0xx, 4xx)
              │  fusione RRF + deduplica (+ reranker opzionale)
              ▼
        SINTETIZZATORE «Docente» (UNICA chiamata al modello grande, streaming)
              ▼
        VERIFICATORE di grounding (copertura per frase, LLM piccolo opzionale)
              ▼  citazioni deterministiche dai metadati reali
        Risposta all'utente
```

Scelte motivate e compromessi richiesti:

* **Orchestratore custom su asyncio, non LangGraph.** Il grafo è piccolo e
  fisso (router → documentale → sotto-agenti → sintesi → verifica), senza
  cicli; un framework di orchestrazione aggiungerebbe dipendenze e overhead
  senza benefici. I messaggi tra agenti restano **tipizzati con Pydantic**
  (`agents/schemas.py`: query, intent, filters, chunks[], timings) e i
  budget sono rigidi: un solo hop orchestratore→documentale, max 3
  sotto-agenti in parallelo, timeout 5 s per agente con fallback a ricerca
  globale non filtrata, nessun ciclo.
* **Streaming vs verifica: modalità `append` (default) o `strict`**
  (`verification.mode` in config). In `append` la risposta va in streaming
  subito e il verificatore appende a fine stream una nota correttiva con le
  frasi prive di riscontro; in `strict` la verifica avviene prima di
  mostrare qualsiasi testo. Compromesso: `append` minimizza la latenza
  percepita, `strict` garantisce che l'operatore veda solo testo già
  verificato.
* **Vector store custom (numpy su file) al posto di Qdrant/Chroma.** Per
  corpora da manuali (10³–10⁵ chunk) la similarità coseno in numpy è
  questione di millisecondi; niente servizi da avviare in ambiente
  air-gapped. L'interfaccia (`retrieval/vector_store.py`: replace/search
  per collection) è sostituibile con Qdrant a parità di contratto.
* **Indice lessicale = SQLite FTS5** (builtin): indispensabile per sigle e
  codici esatti tipo "DWALU", zero dipendenze.
* **Al massimo una chiamata al modello grande per turno** (la sintesi).
  Router e verificatore sono regole/lessico; un LLM **piccolo** (1–3B,
  `llm.small_model`) interviene solo su query ambigue o frasi dubbie, e
  solo se configurato. I lookup strutturati (es. "manutenzioni associate a
  DWALU") escono **senza alcun LLM** (< 1 s).

## 2. Struttura del repository

```
docmentor/
├─ config/        config.yaml, sources.yaml, infocode_map.yaml, synonyms.yaml
├─ ingestion/     pdf_parser, xml_s1000d_parser, chunker, indexer, cli
├─ agents/        orchestrator, doc_agent, section_agents, synthesizer,
│                 verifier, schemas
├─ retrieval/     hybrid_search (FTS5+denso+RRF), embedder, vector_store,
│                 rerank, cache
├─ memory/        conversation (breve termine), long_term (SQLite)
├─ llm/           backends (Ollama, llama.cpp server, fallback estrattivo)
├─ api/           FastAPI: chat SSE, admin, batch, viewer documenti
├─ ui/            web app single-file (nessuna risorsa esterna)
├─ storage/       SQLite + vettori + cache        (in .gitignore)
├─ examples/      manuali FITTIZI (PDF + XML S1000D) e query di esempio
├─ tests/         unit, e2e, offline, batch + generatore fixtures
├─ pipeline.py    flusso end-to-end del turno
├─ batch.py       collaudo/regressione con report MD+CSV
└─ __main__.py    CLI
```

## 3. Installazione (offline, con download una tantum)

Prerequisiti: Python 3.11+. Hardware di riferimento: CPU 8 core,
16–32 GB RAM, GPU opzionale.

```bash
# ---- FASE CON RETE (una tantum) --------------------------------------
python3 -m venv .venv && source .venv/bin/activate
pip install -r docmentor/requirements.txt

# LLM locale (consigliato: Ollama — https://ollama.com)
ollama pull llama3.1:8b            # oppure qwen2.5:7b-instruct (ottimo in italiano)
# facoltativo, per il router/verificatore su query ambigue:
ollama pull qwen2.5:1.5b-instruct  # poi impostare llm.small_model in config.yaml

# embedding locali (facoltativi ma consigliati; senza, si usa solo FTS5/BM25)
pip install sentence-transformers
python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-m3')"

# OCR per PDF scansionati (facoltativo)
sudo apt install tesseract-ocr tesseract-ocr-ita && pip install pytesseract pillow

# ---- DA QUI IN POI LA RETE PUÒ ESSERE DISATTIVATA ---------------------
```

Gli embedding vengono caricati con `local_files_only=True`: a runtime non
viene mai tentato alcun download.

## 4. Uso

```bash
# 1. metti i manuali in documents/ (o manuali/<Macroarea>/...) e/o
#    dichiarali in docmentor/config/sources.yaml (macroarea, nome, path)
# 2. indicizza (idempotente e incrementale, report dei tempi):
python -m docmentor ingest

# 3a. web app locale — http://127.0.0.1:8000
python -m docmentor serve
# 3b. oppure chat nel terminale
python -m docmentor chat

# collaudo/regressione sul file di query (txt/csv/json):
python -m docmentor batch docmentor/examples/esempi_query.txt
# telemetria p50/p95 per stadio:
python -m docmentor stats
# cancellazione esplicita della memoria persistente:
python -m docmentor clear-memory
```

La web app offre: chat con streaming e indicatore «sto consultando…»,
pannello fonti con link cliccabili, **viewer integrato** (PDF aperto alla
pagina citata con `#page=N`, XML renderizzato al data module),
area amministrazione (upload manuali per macroarea, ingestion con
progresso, stato indici, statistiche p50/p95, batch) e **segnalazione
visiva** delle risposte che contengono parti non tratte dai manuali.

## 5. Esempio end-to-end con i documenti fittizi

Il repo include manuali fittizi (`docmentor/examples/manuali/`): l'unità
avionica **DWALU** (5 data module XML S1000D, di cui uno nella variante
legacy `<dmcode>/<assycode>/<infocode>`) e la stazione di ricarica
**SR-20** (PDF). Per provare la piattaforma senza i manuali reali:

```bash
export DOCMENTOR_DOCS=docmentor/examples/manuali   # oppure modifica
# paths.manuals_dir in config.yaml, quindi:
python - <<'PY'
import os, yaml, pathlib
p = pathlib.Path("docmentor/config/config.yaml")
cfg = yaml.safe_load(p.read_text())
cfg["paths"]["manuals_dir"] = "docmentor/examples/manuali"
p.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False))
PY
python -m docmentor ingest
python -m docmentor batch docmentor/examples/esempi_query.txt
python -m docmentor serve
```

Domande da provare: «Qual è la procedura di accensione della DWALU?»,
«e come si spegne?» (anafora), «Mi dici le manutenzioni associate a
DWALU?» (lookup strutturato), «Qual è la capitale della Francia?»
(dichiarazione di assenza).

## 6. Comportamenti garantiti (criteri di accettazione §15)

| Criterio | Dove è implementato / verificato |
|---|---|
| Avvio e risposta a rete disabilitata | `tests/test_offline.py` (socket bloccati) + `_assert_local` sui backend |
| Citazione con link al punto esatto; XML con techName/infoName da dmCode/assyCode/infoCode | `agents/synthesizer.py` (formato §9), viewer in `api/app.py`; `tests/test_e2e.py` |
| Assenza dichiarata; integrazioni esterne solo su richiesta e marcate | `pipeline._out_of_kb_answer`, prompt §13, flag `allow_external` |
| «manutenzioni associate a [codice]» dal lookup, senza voci inventate | `orchestrator.structured_lookup` su SQLite; `tests/test_router_lookup.py` |
| Follow-up anaforici | `memory/conversation.py` (entità corrente); `tests/test_e2e.py` |
| Report batch con obiettivi di latenza e grounding | `batch.py`; `tests/test_batch_api.py` |
| WARNING/CAUTION/NOTE integrali prima del passo | parser+chunker (blocchi atomici); `tests/test_parsers.py` |
| Log tempi per stadio, p50/p95 | `storage/db.py::timing_stats`, comando `stats`, UI admin |

## 7. Test

```bash
pytest docmentor/tests -q     # 36 test: parser, router, retrieval,
                              # verificatore, e2e, offline, batch, API
```

I test creano un ambiente isolato (config, storage e manuali fittizi in
directory temporanea): non toccano i manuali né il database reali.

## 8. Configurazione

Tutto in `docmentor/config/`:

* **config.yaml** — backend e modello LLM (grande e piccolo), embedding,
  top-k, timeout e parallelismo agenti, modalità di verifica
  (`append`/`strict`), soglie cache, obiettivi di latenza, percorsi.
* **sources.yaml** — manifest dei manuali (macroarea, nome, path, formato);
  in alternativa organizzazione per cartella `manuali/<Macroarea>/...`.
* **infocode_map.yaml** — mapping infoCode→sotto-agente, prefissi
  manutentivi, classificazione da titolo (PDF), mappa intento→sotto-agenti.
* **synonyms.yaml** — sinonimi di dominio (accensione ≈ avviamento ≈
  power-on…), usati da router, retrieval e verificatore.

### Note sulla latenza

Obiettivi (configurabili, verificati dal report batch): primo token ≤ 3 s,
risposta completa p50 ≤ 10 s, lookup strutturati ≤ 1 s. Leve implementate:
una sola chiamata LLM per turno, pre-filtri sui metadati prima della
ricerca vettoriale, embedding della query calcolato una volta e condiviso,
collection separate per agente, sotto-agenti in parallelo, cache
(embedding, retrieval, risposte semantiche con invalidazione automatica a
ogni re-ingestion), prompt/KV caching e `keep_alive` lato Ollama, warm-up
all'avvio, streaming token-by-token, early-exit sull'indice strutturato.
