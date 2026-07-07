"""Modalità batch (§10): esegue un file di query (txt/csv/json) e produce
un report Markdown + CSV con risposta, citazioni, esito della verifica di
grounding e tempi per stadio, confrontati con gli obiettivi di latenza.

Serve al collaudo iniziale e come test di regressione dopo ogni modifica.

Uso:  python -m docmentor batch queries.txt [--out report]
"""

from __future__ import annotations

import asyncio
import csv
import io
import json
import time
import uuid
from pathlib import Path
from typing import List, Optional

from .memory.conversation import ConversationMemory
from .pipeline import ChatPipeline
from .settings import get_config


def load_queries(path: Path) -> List[str]:
    text = path.read_text(encoding="utf-8")
    suffix = path.suffix.lower()
    if suffix == ".json":
        data = json.loads(text)
        if isinstance(data, dict):
            data = data.get("queries", [])
        return [str(q["query"] if isinstance(q, dict) else q) for q in data]
    if suffix == ".csv":
        rows = list(csv.reader(io.StringIO(text)))
        if not rows:
            return []
        # prima colonna; salta l'header se non sembra una domanda
        start = 1 if rows[0] and rows[0][0].strip().lower() in ("query", "domanda") else 0
        return [r[0].strip() for r in rows[start:] if r and r[0].strip()]
    return [l.strip() for l in text.splitlines()
            if l.strip() and not l.strip().startswith("#")]


async def run_batch(queries: List[str], fresh_memory_each: bool = False) -> List[dict]:
    pipeline = ChatPipeline()
    session = f"batch-{uuid.uuid4().hex[:8]}"
    memory = ConversationMemory.load(session)
    results: List[dict] = []
    for i, q in enumerate(queries, start=1):
        if fresh_memory_each:
            memory = ConversationMemory.load(f"{session}-{i}")
        t0 = time.perf_counter()
        r = await pipeline.answer(q, memory)
        total = time.perf_counter() - t0
        n_citations = r.answer.count("Fonte:")
        results.append({
            "query": q,
            "answer": r.answer,
            "n_citations": n_citations,
            "out_of_kb": r.out_of_kb,
            "from_cache": r.from_cache,
            "grounded_ratio": (r.verification.grounded_ratio
                               if r.verification else None),
            "grounding_ok": (r.verification.passed
                             if r.verification else (not r.out_of_kb or None)),
            "timings": {k: round(v, 3) for k, v in r.timings.items()},
            "t_total": round(r.timings.get("t_total", total), 3),
            "t_first_token": round(r.timings.get("t_first_token", total), 3),
        })
    return results


def _percentile(values: List[float], q: float) -> float:
    if not values:
        return 0.0
    values = sorted(values)
    return values[min(len(values) - 1, int(len(values) * q))]


def render_markdown(results: List[dict]) -> str:
    cfg = get_config()
    t_first = float(cfg.get("latency_targets.first_token_s", 3.0))
    t_p50 = float(cfg.get("latency_targets.p50_total_s", 10.0))
    totals = [r["t_total"] for r in results]
    firsts = [r["t_first_token"] for r in results]
    p50, p95 = _percentile(totals, 0.5), _percentile(totals, 0.95)
    first_p50 = _percentile(firsts, 0.5)

    lines = ["# DocMentor — Report batch", ""]
    lines.append(f"Query eseguite: **{len(results)}** — "
                 f"totale p50 **{p50:.2f}s** (obiettivo {t_p50}s: "
                 f"{'✅' if p50 <= t_p50 else '❌'}) — "
                 f"totale p95 **{p95:.2f}s** — "
                 f"primo token p50 **{first_p50:.2f}s** (obiettivo {t_first}s: "
                 f"{'✅' if first_p50 <= t_first else '❌'})")
    lines.append("")
    lines.append("| # | Query | Citazioni | Grounding | Fuori KB | t_first | t_total |")
    lines.append("|---|-------|-----------|-----------|----------|---------|---------|")
    for i, r in enumerate(results, start=1):
        g = ("—" if r["grounded_ratio"] is None
             else f"{r['grounded_ratio']:.2f} {'✅' if r['grounding_ok'] else '❌'}")
        lines.append(
            f"| {i} | {r['query'][:60]} | {r['n_citations']} | {g} | "
            f"{'sì' if r['out_of_kb'] else 'no'} | {r['t_first_token']}s | {r['t_total']}s |")
    lines.append("")
    for i, r in enumerate(results, start=1):
        lines.append(f"## {i}. {r['query']}")
        lines.append("")
        lines.append(f"Tempi per stadio: `{r['timings']}`")
        lines.append("")
        lines.append(r["answer"])
        lines.append("")
    return "\n".join(lines)


def render_csv(results: List[dict]) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["query", "n_citations", "grounded_ratio", "grounding_ok",
                     "out_of_kb", "from_cache", "t_first_token", "t_total",
                     "t_routing", "t_retrieval", "t_synthesis", "t_verify",
                     "answer"])
    for r in results:
        t = r["timings"]
        writer.writerow([
            r["query"], r["n_citations"], r["grounded_ratio"],
            r["grounding_ok"], r["out_of_kb"], r["from_cache"],
            r["t_first_token"], r["t_total"],
            t.get("t_routing"), t.get("t_retrieval"),
            t.get("t_synthesis"), t.get("t_verify"),
            r["answer"].replace("\n", " ")[:2000],
        ])
    return buf.getvalue()


def run_batch_files(queries_path: Path, out_prefix: Optional[Path] = None,
                    fresh_memory_each: bool = False) -> dict:
    queries = load_queries(queries_path)
    results = asyncio.run(run_batch(queries, fresh_memory_each))
    out_prefix = out_prefix or queries_path.with_suffix("")
    md_path = Path(f"{out_prefix}.report.md")
    csv_path = Path(f"{out_prefix}.report.csv")
    md_path.write_text(render_markdown(results), encoding="utf-8")
    csv_path.write_text(render_csv(results), encoding="utf-8")
    return {"results": results, "markdown": str(md_path), "csv": str(csv_path)}
