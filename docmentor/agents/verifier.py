"""Verificatore di grounding.

Approccio leggero (per non pagare una seconda inferenza pesante):
copertura PER FRASE tramite overlap lessicale (token stemmati + sinonimi
di dominio) con i chunk citati. Solo se la copertura complessiva scende
sotto soglia (e un modello piccolo è configurato) interviene un secondo
parere LLM. Le frasi non coperte vengono rimosse o marcate con l'avviso.

Compromesso streaming/verifica (configurabile, verification.mode):
* "append" (default): la risposta va in streaming subito; a fine stream la
  verifica appende una nota correttiva ed elimina le frasi non coperte
  dalla versione persistita. Latenza percepita minima.
* "strict": la verifica avviene PRIMA di mostrare la risposta; l'utente
  riceve solo testo già verificato (streaming simulato).
"""

from __future__ import annotations

from typing import List, Set, Tuple

from ..llm.backends import small_chat
from ..settings import get_config
from ..textutils import split_sentences, synonym_map, tokenize
from .schemas import ChunkMeta, VerificationReport
from .synthesizer import EXTERNAL_WARNING

# Frasi "di servizio" del tono docente che non devono essere verificate
# parola per parola contro i manuali.
_META_MARKERS = (
    "vediamo insieme", "al termine controlla", "ricordate", "ricorda",
    "fonte:", "fonti", "[1]", "attenzione: la seguente informazione",
    "per aiutarti al meglio", "in sintesi", "prima di iniziare",
)


def _is_meta(sentence: str) -> bool:
    low = sentence.lower()
    return any(m in low for m in _META_MARKERS) or len(tokenize(sentence)) < 3


def sentence_coverage(sentence: str, kb_tokens: Set[str]) -> float:
    """Frazione dei token informativi della frase presenti nei chunk
    (considerando i sinonimi di dominio)."""
    tokens = tokenize(sentence)
    if not tokens:
        return 1.0
    syn = synonym_map()
    covered = sum(
        1 for t in tokens
        if t in kb_tokens or ({t} | set(syn.get(t, ()))) & kb_tokens
    )
    return covered / len(tokens)


class Verifier:
    def __init__(self):
        cfg = get_config()
        self.mode = str(cfg.get("verification.mode", "append"))
        self.threshold = float(cfg.get("verification.sentence_coverage_threshold", 0.45))
        self.min_ratio = float(cfg.get("verification.min_grounded_ratio", 0.30))

    # ------------------------------------------------------------------
    def verify(self, answer: str, chunks: List[ChunkMeta]) -> Tuple[str, VerificationReport]:
        """Ritorna (risposta eventualmente corretta, report)."""
        kb_tokens: Set[str] = set()
        for c in chunks:
            kb_tokens.update(tokenize(c.text))
            kb_tokens.update(tokenize(c.section))

        # la parte già dichiarata esterna non va verificata contro i manuali
        body, _, external = answer.partition(EXTERNAL_WARNING)

        sentences = split_sentences(body)
        checkable = [s for s in sentences if not _is_meta(s)]
        unsupported: List[str] = []
        for s in checkable:
            if sentence_coverage(s, kb_tokens) < self.threshold:
                unsupported.append(s)

        grounded_ratio = (
            1.0 if not checkable else 1.0 - len(unsupported) / len(checkable)
        )

        # secondo parere del modello piccolo sulle sole frasi dubbie
        if unsupported and grounded_ratio < 1.0:
            unsupported = self._second_opinion(unsupported, chunks)
            grounded_ratio = (
                1.0 if not checkable else 1.0 - len(unsupported) / len(checkable)
            )

        passed = grounded_ratio >= self.min_ratio
        report = VerificationReport(
            grounded_ratio=round(grounded_ratio, 3),
            unsupported_sentences=unsupported,
            mode=self.mode,
            passed=passed,
        )

        corrected = answer
        if unsupported and passed:
            if self.mode == "strict":
                for s in unsupported:  # rimozione preventiva
                    corrected = corrected.replace(s, "").replace("  ", " ")
                corrected = corrected.strip()
            else:  # append: nota correttiva in coda
                corrected += (
                    "\n\n⚠️ Nota del verificatore: le seguenti affermazioni "
                    "non hanno un riscontro diretto nei passaggi citati e "
                    "vanno verificate sui manuali prima di essere applicate:\n"
                    + "\n".join(f"– {s}" for s in unsupported)
                )
        return corrected, report

    # ------------------------------------------------------------------
    def _second_opinion(self, sentences: List[str], chunks: List[ChunkMeta]) -> List[str]:
        """LLM piccolo (se configurato) per ridurre i falsi positivi del
        controllo lessicale. In sua assenza si resta prudenti: la frase
        rimane segnalata."""
        context = "\n".join(c.text[:800] for c in chunks[:4])
        still: List[str] = []
        for s in sentences[:5]:
            reply = small_chat([
                {"role": "system",
                 "content": "Rispondi SOLO 'si' o 'no'. 'si' se la frase è "
                            "deducibile dal contesto, 'no' altrimenti."},
                {"role": "user", "content": f"CONTESTO:\n{context}\n\nFRASE: {s}"},
            ], max_tokens=4)
            if reply is None or not reply.strip().lower().startswith("si"):
                still.append(s)
        still.extend(sentences[5:])
        return still
