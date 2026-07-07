"""Criterio §15.1: con la rete DISABILITATA la piattaforma si avvia e
risponde. Il test blocca ogni apertura di socket (tranne quelle interne a
localhost necessarie ai test ASGI in-process, che comunque non escono
dalla macchina) e ripete ingestion + turno di chat completo.
"""

from __future__ import annotations

import asyncio
import socket

import pytest


@pytest.fixture()
def no_network(monkeypatch):
    real_socket = socket.socket

    class BlockedSocket(real_socket):
        def connect(self, address):
            raise OSError(f"rete disabilitata dal test: connect({address!r})")

        def connect_ex(self, address):
            raise OSError(f"rete disabilitata dal test: connect_ex({address!r})")

    monkeypatch.setattr(socket, "socket", BlockedSocket)
    # blocca anche le risoluzioni DNS
    monkeypatch.setattr(
        socket, "getaddrinfo",
        lambda *a, **k: (_ for _ in ()).throw(OSError("rete disabilitata")),
    )
    yield


def test_platform_answers_with_network_disabled(env, no_network):
    from docmentor.memory.conversation import ConversationMemory
    from docmentor.pipeline import ChatPipeline

    pipeline = ChatPipeline()
    pipeline.warmup()  # non deve sollevare nemmeno senza rete
    memory = ConversationMemory.load("offline-test")
    r = asyncio.run(pipeline.answer(
        "Qual è la procedura di accensione della DWALU?", memory))
    assert not r.out_of_kb
    assert "Fonte:" in r.answer


def test_ingestion_with_network_disabled(env, no_network):
    from docmentor.ingestion.indexer import ingest

    report = ingest()  # idempotente: file invariati, ma percorre la pipeline
    assert not report.errors


def test_llm_backend_refuses_non_local_urls(env):
    from docmentor.llm.backends import _assert_local

    _assert_local("http://localhost:11434")   # ok
    _assert_local("http://127.0.0.1:8080")    # ok
    with pytest.raises(RuntimeError):
        _assert_local("https://api.example.com/v1")
