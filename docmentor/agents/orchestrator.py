"""Orchestratore (router): classifica la richiesta e la instrada.

Per ridurre la latenza il routing è DETERMINISTICO dove possibile:
1. regole + dizionario di sinonimi di dominio per l'intento;
2. match sull'indice strutturato (lookup S1000D + anagrafica documenti)
   per macroarea, documento ed entità;
3. la memoria conversazionale risolve i riferimenti anaforici;
4. un LLM piccolo interviene SOLO sulle query ambigue (se configurato);
5. se l'ambiguità resta: più agenti documentali in parallelo, oppure una
   sola domanda di chiarimento mirata.

Early-exit: le interrogazioni per codice/sistema ("le manutenzioni
associate a DWALU?") si risolvono sull'indice strutturato senza ricerca
vettoriale né LLM (obiettivo < 1 s).
"""

from __future__ import annotations

import json
import re
from typing import Dict, List, Optional, Tuple

from ..llm.backends import small_chat
from ..memory.conversation import ConversationMemory
from ..settings import get_config, get_infocode_map
from ..storage import db
from ..textutils import CODE_RE, stem, strip_accents, tokenize
from .schemas import RoutingDecision

# intento -> prefissi delle parole chiave che lo attivano. L'ordine conta:
# a parità di riscontri vince il primo, quindi gli intenti "negativi"
# (disconnessione, rimozione, spegnimento) precedono i corrispettivi positivi.
_INTENT_KEYWORDS: Dict[str, List[str]] = {
    "disconnessione": ["disconness", "disconnett", "scollegament", "scolleg",
                       "disconnect"],
    "rimozione": ["rimozion", "rimuov", "smontagg", "smont"],
    "spegnimento": ["spegn", "spegniment", "arrest", "shutdown", "disattiv",
                    "power-off", "stop"],
    "accensione": ["accension", "accend", "avvi", "avviament", "attiv",
                   "power-on", "start", "startup"],
    "installazione": ["install", "istall", "montagg", "mont"],
    "connessione": ["conness", "connett", "collegament", "colleg", "cablagg"],
    "apertura": ["apertur", "apr"],
    "chiusura": ["chiusur", "chiud"],
    "manutenzione": ["manutenzion", "manuten", "manutien", "manutentiv", "sostituzion",
                     "sostitu", "ispezion", "riparazion", "ripar", "servicing",
                     "lubrific", "puliz"],
    "guasti": ["guast", "avar", "anomal", "sintom", "failure", "fault"],
    "descrizione": ["descrizion", "descriv", "composizion", "compost",
                    "component", "struttur", "architettur", "cos'", "cose"],
}

_LIST_RE = re.compile(
    r"\b(elenc\w*|lista|quali|tutte le|tutti i)\b.*\b(procedur\w*|manutenzion\w*|"
    r"operazion\w*|attivit\w*)\b|\bmanutenzioni associate\b|\bprocedure associate\b",
    re.IGNORECASE,
)

_GENERIC_WORDS = {"sistema", "unita", "unità", "apparato", "manuale", "procedura"}


class Orchestrator:
    def __init__(self):
        self._vocab: Optional[dict] = None

    # ------------------------------------------------------------------
    # vocabolario dei sistemi noti (da lookup + sezioni), per il matching entità
    def _load_vocab(self) -> dict:
        if self._vocab is not None:
            return self._vocab
        conn = db.connect()
        systems: Dict[str, str] = {}   # forma normalizzata -> forma originale
        for row in conn.execute(
            "SELECT DISTINCT sistema_strumento AS s, macroarea FROM chunks "
            "WHERE sistema_strumento != ''"
        ):
            for part in re.split(r"\s*/\s*", row["s"]):
                part = part.strip()
                if 2 < len(part) <= 60:
                    systems.setdefault(part.lower(), part)
        for row in conn.execute("SELECT DISTINCT techname FROM lookup WHERE techname != ''"):
            for part in re.split(r"\s*/\s*", row["techname"]):
                part = part.strip()
                if 2 < len(part) <= 60:
                    systems.setdefault(part.lower(), part)
        macroaree = db.list_macroaree()
        documents = [r["name"] for r in db.list_documents()]
        self._vocab = {"systems": systems, "macroaree": macroaree,
                       "documents": documents}
        return self._vocab

    def invalidate(self) -> None:
        self._vocab = None

    # ------------------------------------------------------------------
    def classify_intent(self, question: str) -> str:
        if _LIST_RE.search(question):
            return "elenco_procedure"
        # matching per PREFISSO di parola: "colleg" non deve matchare
        # dentro "scollega" (che appartiene a disconnessione)
        words = re.findall(r"[a-z0-9-]+", strip_accents(question.lower()))
        best, best_hits = "generico", 0
        for intent, keys in _INTENT_KEYWORDS.items():
            hits = sum(1 for k in keys if any(w.startswith(k) for w in words))
            if hits > best_hits:
                best, best_hits = intent, hits
        return best

    # ------------------------------------------------------------------
    def extract_entities(self, question: str) -> Tuple[List[str], List[str]]:
        """(entità di sistema note, sigle/codici). Le sigle maiuscole non
        nel vocabolario restano comunque codici candidati (es. DWALU)."""
        vocab = self._load_vocab()
        entities: List[str] = []
        low = strip_accents(question.lower())
        for norm, original in vocab["systems"].items():
            if norm in _GENERIC_WORDS or original in entities:
                continue
            # match a confini di parola: "unit" non deve matchare "unità"
            if re.search(rf"(?<![a-z0-9]){re.escape(norm)}(?![a-z0-9])", low):
                entities.append(original)
        codes = [c for c in CODE_RE.findall(question)
                 if c.lower() not in _GENERIC_WORDS and len(c) >= 3]
        # più specifico prima (es. "ANTENNA BOX ASSEMBLY" prima di "ASU")
        entities.sort(key=len, reverse=True)
        return entities, codes

    # ------------------------------------------------------------------
    def route_macroaree(self, question: str, entities: List[str],
                        memory: ConversationMemory) -> List[str]:
        vocab = self._load_vocab()
        macroaree: List[str] = [m for m in vocab["macroaree"]
                                if m.lower() in question.lower()]
        if not macroaree and entities:
            marks = ",".join("?" * len(entities))
            rows = db.connect().execute(
                "SELECT DISTINCT macroarea FROM chunks WHERE "
                + " OR ".join(["sistema_strumento LIKE ?"] * len(entities)),
                [f"%{e}%" for e in entities],
            ).fetchall()
            macroaree = [r["macroarea"] for r in rows]
        if not macroaree and memory.current_macroarea:
            macroaree = [memory.current_macroarea]
        if not macroaree:
            macroaree = vocab["macroaree"]  # tutte, in parallelo
        return macroaree

    # ------------------------------------------------------------------
    def _llm_disambiguate(self, question: str) -> Optional[str]:
        """LLM piccolo per le sole query ambigue (mai il modello grande)."""
        intents = list(_INTENT_KEYWORDS) + ["elenco_procedure", "generico"]
        reply = small_chat([
            {"role": "system",
             "content": "Classifica la domanda dell'operatore in uno di questi "
                        f"intenti: {', '.join(intents)}. Rispondi SOLO con "
                        "l'intento, una parola."},
            {"role": "user", "content": question},
        ], max_tokens=8)
        if reply:
            word = reply.strip().split()[0].lower()
            if word in intents:
                return word
        return None

    # ------------------------------------------------------------------
    def route(self, question: str, memory: ConversationMemory) -> RoutingDecision:
        resolved = memory.resolve_query(question)
        intent = self.classify_intent(resolved)
        if intent == "generico":
            intent = self._llm_disambiguate(resolved) or "generico"
        entities, codes = self.extract_entities(resolved)
        macroaree = self.route_macroaree(resolved, entities, memory)

        # early-exit strutturato: elenco procedure/manutenzioni per codice
        structured = intent == "elenco_procedure" and bool(entities or codes)

        clarification = ""
        if (intent == "generico" and not entities and not codes
                and not memory.turns
                and get_config().get("agents.clarify_when_ambiguous", True)
                and len(tokenize(question)) <= 1):
            docs = ", ".join(f"«{d}»" for d in self._load_vocab()["documents"][:6])
            clarification = (
                "Per aiutarti al meglio mi serve un riferimento più preciso: "
                f"di quale sistema o procedura parliamo? I manuali disponibili sono: {docs}."
            )

        return RoutingDecision(
            intent=intent, macroaree=macroaree,
            entities=entities, codes=codes,
            structured_lookup=structured,
            clarification=clarification,
            resolved_query=resolved,
        )

    # ------------------------------------------------------------------
    # Lookup strutturato (early-exit): manutenzioni/procedure per codice
    # ------------------------------------------------------------------
    def structured_lookup(self, decision: RoutingDecision) -> List[dict]:
        """Risolve sull'indice strutturato: match esatto o fuzzy del codice/
        sistema su techName e codici → filtro infoCode di manutenzione →
        elenco (techName, infoName, dmCode, ...). Nessuna voce inventata:
        tutto viene dalla tabella di lookup."""
        conn = db.connect()
        terms = decision.codes + decision.entities
        if not terms:
            return []
        prefixes = get_infocode_map().get("maintenance_prefixes", ["2", "3", "6", "9"])
        rows_out: List[dict] = []
        seen = set()
        for term in terms:
            like = f"%{term}%"
            rows = conn.execute(
                "SELECT l.*, d.macroarea, d.name AS document, d.path, d.formato "
                "FROM lookup l JOIN documents d ON d.id = l.doc_id "
                "WHERE l.techname LIKE ? OR l.dmcode LIKE ? OR l.infoname LIKE ?",
                (like, like, like),
            ).fetchall()
            if not rows:  # fuzzy leggero: match sui token del techname
                t = stem(strip_accents(term.lower()))
                rows = [r for r in conn.execute(
                    "SELECT l.*, d.macroarea, d.name AS document, d.path, d.formato "
                    "FROM lookup l JOIN documents d ON d.id = l.doc_id")
                    if t and t in strip_accents((r["techname"] or "").lower())]
            for r in rows:
                if r["dmcode"] in seen:
                    continue
                seen.add(r["dmcode"])
                rows_out.append(dict(r))
        wants_maintenance = "manuten" in strip_accents(decision.resolved_query.lower())
        if wants_maintenance:
            # SOLO i data module con infoCode di manutenzione: se non ce ne
            # sono l'elenco resta vuoto, mai voci fuori tema
            return [r for r in rows_out
                    if any((r["infocode"] or "").startswith(p) for p in prefixes)]
        return rows_out
