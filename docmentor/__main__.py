"""CLI principale di DocMentor.

    python -m docmentor ingest [--force]     indicizza i manuali
    python -m docmentor chat                 chat interattiva nel terminale
    python -m docmentor serve                web app locale (FastAPI)
    python -m docmentor batch FILE           esegue le query e produce il report
    python -m docmentor stats                p50/p95 dei tempi per stadio
    python -m docmentor clear-memory         cancella la memoria persistente
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path


def cmd_ingest(args) -> None:
    from .ingestion.cli import main as ingest_main

    ingest_main(["--force"] if args.force else [])


def cmd_chat(args) -> None:
    from .llm.backends import get_backend
    from .memory.conversation import ConversationMemory
    from .pipeline import ChatPipeline

    pipeline = ChatPipeline()
    pipeline.warmup()
    memory = ConversationMemory.load(args.session)
    backend = get_backend()
    print(f"\n=== DocMentor — assistente locale sui manuali tecnici ===")
    print(f"Motore LLM: {backend.name} (locale). Comandi: /reset, /esci\n")

    async def one_turn(q: str) -> None:
        async for ev in pipeline.run_turn(q, memory, allow_external=False):
            if ev["type"] == "status":
                print(f"  [{ev['text']}]", flush=True)
            elif ev["type"] == "token":
                print(ev["text"], end="", flush=True)
            elif ev["type"] == "done":
                t = ev.get("timings", {})
                print(f"\n  (t_first {t.get('t_first_token', 0):.2f}s, "
                      f"t_total {t.get('t_total', 0):.2f}s)")

    while True:
        try:
            q = input("Tu > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nArrivederci!")
            break
        if not q:
            continue
        if q.lower() in ("/esci", "/exit", "/quit"):
            break
        if q.lower() == "/reset":
            memory.clear()
            print("Memoria della conversazione azzerata.\n")
            continue
        asyncio.run(one_turn(q))
        print()


def cmd_serve(args) -> None:
    import uvicorn

    from .settings import get_config

    cfg = get_config()
    uvicorn.run(
        "docmentor.api.app:app",
        host=args.host or str(cfg.get("server.host", "127.0.0.1")),
        port=args.port or int(cfg.get("server.port", 8000)),
        log_level="info",
    )


def cmd_batch(args) -> None:
    from .batch import run_batch_files

    out = run_batch_files(Path(args.file),
                          Path(args.out) if args.out else None,
                          fresh_memory_each=args.fresh_memory)
    ok = sum(1 for r in out["results"] if r["grounding_ok"] in (True, None))
    print(f"Eseguite {len(out['results'])} query — grounding ok: {ok}.")
    print(f"Report: {out['markdown']}  |  {out['csv']}")


def cmd_stats(_args) -> None:
    from .storage import db

    stats = db.timing_stats()
    if not stats:
        print("Nessun dato: esegui qualche query prima.")
        return
    print(f"{'stadio':<22}{'n':>6}{'p50 (s)':>10}{'p95 (s)':>10}")
    for stage, s in sorted(stats.items()):
        print(f"{stage:<22}{s['n']:>6}{s['p50']:>10.3f}{s['p95']:>10.3f}")


def cmd_clear_memory(_args) -> None:
    from .memory import long_term

    long_term.clear_all()
    print("Memoria persistente cancellata (sessioni, messaggi, cache risposte).")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="docmentor", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("ingest", help="indicizza i manuali (PDF/XML)")
    p.add_argument("--force", action="store_true")
    p.set_defaults(fn=cmd_ingest)

    p = sub.add_parser("chat", help="chat interattiva")
    p.add_argument("--session", default="cli")
    p.set_defaults(fn=cmd_chat)

    p = sub.add_parser("serve", help="web app locale")
    p.add_argument("--host", default=None)
    p.add_argument("--port", type=int, default=None)
    p.set_defaults(fn=cmd_serve)

    p = sub.add_parser("batch", help="esegue un file di query e produce il report")
    p.add_argument("file")
    p.add_argument("--out", default=None)
    p.add_argument("--fresh-memory", action="store_true",
                   help="memoria nuova per ogni query (default: condivisa)")
    p.set_defaults(fn=cmd_batch)

    p = sub.add_parser("stats", help="p50/p95 dei tempi per stadio")
    p.set_defaults(fn=cmd_stats)

    p = sub.add_parser("clear-memory", help="cancella la memoria persistente")
    p.set_defaults(fn=cmd_clear_memory)

    args = parser.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
