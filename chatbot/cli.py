"""Interfaccia a riga di comando del chatbot.

Uso:
    python -m chatbot ingest              # (ri)costruisce l'indice dai manuali
    python -m chatbot chat                # avvia la chat interattiva
    python -m chatbot ask "domanda..."    # risposta singola
    python -m chatbot web                 # interfaccia web locale (gradio)
"""

from __future__ import annotations

import argparse
import sys

from . import config
from .engine import ChatEngine
from .indexer import build_index
from .llm import get_backend
from .retriever import KnowledgeBase


def _load_engine(backend_name: str | None = None) -> ChatEngine:
    try:
        kb = KnowledgeBase.load(config.INDEX_DIR)
    except FileNotFoundError:
        print("Indice non trovato: lo costruisco ora dai manuali...\n")
        kb = build_index()
    backend = get_backend(backend_name)
    print(f"Motore LLM locale in uso: {backend.name}")
    if backend.name == "estrattivo":
        print(
            "  (Nessun motore llama trovato: le risposte saranno estratti\n"
            "   fedeli dei manuali. Per risposte discorsive installa Ollama\n"
            "   → https://ollama.com, poi: ollama pull llama3.1:8b)"
        )
    return ChatEngine(kb, backend)


def cmd_ingest(_: argparse.Namespace) -> None:
    build_index()


def cmd_ask(args: argparse.Namespace) -> None:
    engine = _load_engine(args.backend)
    answer = engine.ask(" ".join(args.question))
    print("\n" + answer.text)


def cmd_chat(args: argparse.Namespace) -> None:
    engine = _load_engine(args.backend)
    print(
        "\n=== ChatBot Operatori — assistente sui manuali tecnici ===\n"
        "Rispondo solo in base ai manuali caricati (PDF/XML).\n"
        "Comandi: /reset azzera la conversazione, /esci per uscire.\n"
    )
    while True:
        try:
            question = input("Tu > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nArrivederci!")
            break
        if not question:
            continue
        if question.lower() in {"/esci", "/exit", "/quit"}:
            print("Arrivederci!")
            break
        if question.lower() == "/reset":
            engine.reset()
            print("Memoria della conversazione azzerata.\n")
            continue
        answer = engine.ask(question)
        print("\nBot > " + answer.text + "\n")


def cmd_web(args: argparse.Namespace) -> None:
    from .webapp import launch

    launch(backend_name=args.backend)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(
        prog="chatbot",
        description="Chatbot locale (RAG) sui manuali tecnici PDF/XML.",
    )
    parser.add_argument(
        "--backend",
        choices=["ollama", "llamacpp"],
        default=None,
        help="motore LLM locale preferito (default: ollama)",
    )
    sub = parser.add_subparsers(dest="command")

    sub.add_parser("ingest", help="(ri)costruisce l'indice dai manuali")

    p_ask = sub.add_parser("ask", help="fa una singola domanda")
    p_ask.add_argument("question", nargs="+", help="la domanda da porre")

    sub.add_parser("chat", help="chat interattiva (default)")
    sub.add_parser("web", help="interfaccia web locale (richiede gradio)")

    args = parser.parse_args(argv)
    command = args.command or "chat"
    {
        "ingest": cmd_ingest,
        "ask": cmd_ask,
        "chat": cmd_chat,
        "web": cmd_web,
    }[command](args)


if __name__ == "__main__":
    main()
