"""Interfaccia web locale del chatbot (opzionale, richiede gradio).

Avvio:  python -m chatbot web
Poi apri http://localhost:7860 nel browser. Tutto resta sulla macchina
locale: nessun dato viene inviato all'esterno.
"""

from __future__ import annotations

from . import config
from .engine import ChatEngine
from .indexer import build_index
from .llm import get_backend
from .retriever import KnowledgeBase


def launch(backend_name: str | None = None) -> None:
    try:
        import gradio as gr
    except ImportError:
        raise SystemExit(
            "L'interfaccia web richiede gradio: pip install gradio\n"
            "In alternativa usa la chat testuale: python -m chatbot chat"
        )

    try:
        kb = KnowledgeBase.load(config.INDEX_DIR)
    except FileNotFoundError:
        kb = build_index()
    engine = ChatEngine(kb, get_backend(backend_name))

    def respond(message, history):
        return engine.ask(message).text

    def reset():
        engine.reset()

    demo = gr.ChatInterface(
        fn=respond,
        title="ChatBot Operatori — Manuali tecnici",
        description=(
            "Assistente locale per operatori e manutentori. Risponde "
            "esclusivamente in base ai manuali PDF/XML caricati, citando "
            f"sempre la fonte. Motore LLM: {engine.backend.name} (locale)."
        ),
        examples=[
            "Quale è la procedura di accensione?",
            "Come si spegne il sistema?",
            "Come si manutiene l'unità ASU?",
            "Mi dici le manutenzioni associate all'Antenna Box Assembly?",
        ],
    )
    demo.load(reset)
    # server_name 127.0.0.1: l'interfaccia è raggiungibile SOLO in locale
    demo.launch(server_name="127.0.0.1", share=False)
