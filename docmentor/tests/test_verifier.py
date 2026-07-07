"""Test del verificatore di grounding."""

from __future__ import annotations

from docmentor.agents.schemas import ChunkMeta
from docmentor.agents.verifier import Verifier


def _chunk(text: str) -> ChunkMeta:
    return ChunkMeta(chunk_id=1, text=text, macroarea="Aviazione",
                     document="DWALU", formato="xml")


def test_grounded_answer_passes(env):
    v = Verifier()
    chunks = [_chunk("Portare l'interruttore DWALU sul pannello superiore in "
                     "posizione ON. Attendere il completamento dell'autotest.")]
    answer = ("Per accendere la DWALU portare l'interruttore sul pannello "
              "superiore in posizione ON. Poi attendere il completamento "
              "dell'autotest.")
    corrected, report = v.verify(answer, chunks)
    assert report.passed
    assert report.grounded_ratio == 1.0
    assert corrected == answer  # nessuna nota correttiva


def test_unsupported_sentence_flagged_in_append_mode(env):
    v = Verifier()
    v.mode = "append"
    chunks = [_chunk("Portare l'interruttore DWALU in posizione ON.")]
    answer = ("Portare l'interruttore DWALU in posizione ON. "
              "Il condensatore quantico va ricalibrato ogni tre lune piene "
              "secondo il calendario gregoriano astrale.")
    corrected, report = v.verify(answer, chunks)
    assert report.unsupported_sentences
    assert "Nota del verificatore" in corrected


def test_unsupported_sentence_removed_in_strict_mode(env):
    v = Verifier()
    v.mode = "strict"
    chunks = [_chunk("Portare l'interruttore DWALU in posizione ON.")]
    bad = ("Il condensatore quantico va ricalibrato ogni tre lune piene "
           "secondo il calendario gregoriano astrale.")
    answer = "Portare l'interruttore DWALU in posizione ON. " + bad
    corrected, report = v.verify(answer, chunks)
    assert bad not in corrected
    assert "posizione ON" in corrected


def test_totally_ungrounded_fails(env):
    v = Verifier()
    chunks = [_chunk("Portare l'interruttore DWALU in posizione ON.")]
    answer = ("La marmitta catalitica del trattore va sostituita con ricambi "
              "originali. Il fusibile della lavatrice si trova nel cassetto. "
              "Aggiungere sale grosso nella vaschetta apposita.")
    _, report = v.verify(answer, chunks)
    assert not report.passed
