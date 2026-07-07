# ChatBot Operatori — Assistente locale sui manuali tecnici

Chatbot **con memoria conversazionale** che lavora **interamente in locale**
(motore tipo *llama*, **nessuna chiamata ad API esterne**) e assiste — con il
tono di un docente che insegna — **operatori e manutentori** nelle operazioni
di **installazione, apertura, chiusura, connessione, disconnessione,
accensione, spegnimento e manutenzione** di strumenti del mondo
dell'aviazione e dell'automotive.

Il chatbot risponde **esclusivamente** sulla base di conoscenza estratta dai
manuali in input (**PDF** e **XML S1000D** nella cartella `documents/`):

- se l'informazione **non è nei manuali**, lo dichiara apertamente;
- se aggiunge una considerazione non tratta dai manuali, la fa precedere
  dall'avviso: *"⚠️ ATTENZIONE: la seguente informazione NON proviene dai
  manuali in input"*;
- **ogni risposta cita la fonte** con il nome del documento (macroarea +
  nome), il codice **DMC**, la pagina e il **link al documento**;
- per i manuali **XML** legge i tag `dmCode` (con i campi `assyCode` e
  `infoCode`) e restituisce i corrispondenti **`techName`** e **`infoName`**.

---

## Architettura

```
documents/  (PDF + XML S1000D)
     │  python -m chatbot ingest
     ▼
 Indice locale (index/) ── sezioni per data module con DMC, titolo, pagina
     │
     ▼
 Retrieval ibrido: BM25 (puro Python, sempre offline)
                   + embeddings locali opzionali (sentence-transformers)
     │
     ▼
 Motore LLM LOCALE (Ollama o llama-cpp-python — nessuna API esterna)
     │
     ▼
 Risposta "da docente" + citazione fonti con link + avvisi fuori-manuale
```

| Modulo | Ruolo |
|---|---|
| `chatbot/pdf_loader.py` | spezza i PDF in sezioni per data module (titolo, DMC, pagine) |
| `chatbot/xml_loader.py` | data module S1000D: `dmCode`/`assyCode`/`infoCode` → `techName`/`infoName` |
| `chatbot/retriever.py` | BM25 + stemming italiano + sinonimi di dominio + embeddings opzionali |
| `chatbot/llm.py` | backend locali: Ollama, llama-cpp-python, fallback estrattivo |
| `chatbot/memory.py` | memoria conversazionale e riscrittura dei follow-up |
| `chatbot/engine.py` | orchestrazione RAG, citazioni, controllo "fuori manuale" |
| `chatbot/cli.py` | comandi `ingest`, `chat`, `ask`, `web` |

## Installazione

```bash
# 1. dipendenze Python (minime)
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. motore LLM locale (consigliato: Ollama — https://ollama.com)
ollama pull llama3.1:8b        # o un altro modello locale a scelta

# 3. costruzione dell'indice dai manuali in documents/
python -m chatbot ingest
```

Opzionali (migliorano ricerca e fruibilità, sempre in locale):

```bash
pip install sentence-transformers   # retrieval semantico multilingue
pip install gradio                  # interfaccia web locale
pip install llama-cpp-python        # per usare modelli GGUF senza Ollama
```

> **Nota offline**: senza Ollama e senza sentence-transformers il chatbot
> funziona comunque (BM25 + modalità estrattiva): riporta fedelmente le
> sezioni pertinenti dei manuali con le relative fonti.

## Uso

```bash
python -m chatbot chat            # chat interattiva con memoria
python -m chatbot ask "Quale è la procedura di accensione?"
python -m chatbot web             # interfaccia web su http://localhost:7860
python -m chatbot ingest          # da rilanciare quando cambiano i manuali
```

Esempi di domande (dal documento `Domande_ADT_rev_01.docx`):

- *Quale è la procedura di accensione?* / *Come si accende?*
- *Come si spegne?*
- *Come si manutiene?*
- *Mi dici le manutenzioni associate al Cestello XARA?*
- *Come è composto il Sistema NA-30S MK2 (ADT)?*
- *Qual è la procedura di sostituzione del KIT ESTRAIBILE 3 FAN della CPDU?*

Comandi in chat: `/reset` azzera la memoria, `/esci` chiude.

### Esempio di risposta

> Vediamo insieme la procedura. Prima di operare, il manuale richiede di
> verificare i breakers CB01, CB04 e CB05 dell'unità CPDU... [1]
>
> 📚 **Fonti (dai manuali in input):**
> [1] **USMA BORDO ANTENNA SENSORS UNIT - 2.1 - NA-30S MK2 / ASU - Procedura
> di accensione** — DMC: `NA30SMK2AAAAAA-AAAA-HC5-11-0001-01AAA-131A-A` —
> assyCode: 0001 — infoCode: 131 — pag. 46 —
> [apri il documento](documents/USMA_BORDO_ANTENNA_SENSORS_UNIT.pdf#page=46)

## Configurazione

Variabili d'ambiente principali (vedi `chatbot/config.py`):

| Variabile | Default | Significato |
|---|---|---|
| `CHATBOT_LLM_BACKEND` | `ollama` | `ollama` o `llamacpp` |
| `CHATBOT_OLLAMA_MODEL` | `llama3.1:8b` | modello Ollama locale |
| `CHATBOT_LLAMACPP_MODEL` | — | percorso del file `.gguf` |
| `CHATBOT_DOCUMENTS_DIR` | `documents/` | cartella dei manuali |
| `CHATBOT_TOP_K` | `5` | sezioni passate al modello |
| `CHATBOT_MIN_SCORE` | `0.35` | sotto questa copertura scatta l'avviso fuori-manuale |

## Garanzie di aderenza ai manuali

1. **Prompt vincolato**: il modello riceve solo le sezioni recuperate dai
   manuali e l'istruzione, non derogabile, di usare unicamente quelle.
2. **Soglia di copertura**: se i termini della domanda non trovano riscontro
   nei manuali, la risposta è *"Questa informazione non è presente nei
   manuali a mia disposizione."* — senza inventare nulla.
3. **Avviso esplicito** quando il riscontro è solo parziale o quando il
   modello aggiunge considerazioni generali non tratte dai manuali.
4. **Fonti sempre in coda** alla risposta, generate dal motore (non dal
   modello): nome documento, DMC, `assyCode`, `infoCode`, `techName`/
   `infoName` (per gli XML), pagina e link al file.
5. **Nessuna rete**: i backend LLM girano su `localhost`; l'indice e gli
   embeddings sono file locali.
