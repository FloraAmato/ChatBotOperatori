"""API FastAPI locale: chat (SSE), admin, batch, viewer documenti.

Tutto gira su localhost; nessuna risorsa esterna (niente CDN: la UI è un
singolo file statico). I link delle citazioni puntano al viewer integrato:
* /viewer/pdf/<path>#page=N   — PDF aperto alla pagina citata
* /viewer/xml/<path>?dm=...   — data module XML renderizzato
"""

from __future__ import annotations

import asyncio
import json
import shutil
import time
import uuid
from pathlib import Path
from typing import Optional

from contextlib import asynccontextmanager

from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import (FileResponse, HTMLResponse, JSONResponse,
                               StreamingResponse)
from pydantic import BaseModel

from ..ingestion.indexer import ingest
from ..memory import long_term
from ..memory.conversation import ConversationMemory
from ..pipeline import ChatPipeline
from ..settings import REPO_ROOT, get_config
from ..storage import db

_pipeline: Optional[ChatPipeline] = None
_ingest_state = {"running": False, "progress": "", "report": "", "ts": 0.0}


def pipeline() -> ChatPipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = ChatPipeline()
    return _pipeline


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    # warm-up del modello in background per evitare il costo del primo turno
    asyncio.get_running_loop().run_in_executor(None, pipeline().warmup)
    yield


app = FastAPI(title="DocMentor", docs_url="/api/docs", lifespan=_lifespan)


# ---------------------------------------------------------------------------
# Chat (SSE)
# ---------------------------------------------------------------------------
class ChatRequest(BaseModel):
    message: str
    session_id: str = "web"
    allow_external: bool = False


def _sse(event: dict) -> str:
    return f"data: {json.dumps(event, ensure_ascii=False)}\n\n"


@app.post("/api/chat")
async def chat(req: ChatRequest):
    memory = ConversationMemory.load(req.session_id)

    async def stream():
        try:
            async for ev in pipeline().run_turn(req.message, memory,
                                                allow_external=req.allow_external):
                yield _sse(ev)
        except Exception as e:
            yield _sse({"type": "error", "text": str(e)})

    return StreamingResponse(stream(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache"})


@app.post("/api/chat/reset")
async def chat_reset(req: ChatRequest):
    memory = ConversationMemory.load(req.session_id)
    memory.clear()
    return {"ok": True}


# ---------------------------------------------------------------------------
# Amministrazione
# ---------------------------------------------------------------------------
@app.get("/api/admin/status")
async def admin_status():
    docs = [dict(r) for r in db.list_documents()]
    return {
        "documents": docs,
        "macroaree": db.list_macroaree(),
        "corpus_version": db.corpus_version(),
        "ingest": _ingest_state,
        "stats": db.timing_stats(),
        "latency_targets": {
            "first_token_s": get_config().get("latency_targets.first_token_s"),
            "p50_total_s": get_config().get("latency_targets.p50_total_s"),
        },
    }


@app.post("/api/admin/upload")
async def admin_upload(macroarea: str = Form(...), file: UploadFile = File(...)):
    if not file.filename or not file.filename.lower().endswith((".pdf", ".xml")):
        raise HTTPException(400, "Sono ammessi solo file .pdf e .xml")
    manuals_dir = get_config().path("paths.manuals_dir", "documents")
    target_dir = manuals_dir / macroarea
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / Path(file.filename).name
    with open(target, "wb") as f:
        shutil.copyfileobj(file.file, f)
    return {"ok": True, "path": str(target.relative_to(REPO_ROOT))}


@app.post("/api/admin/ingest")
async def admin_ingest(background: BackgroundTasks, force: bool = False):
    if _ingest_state["running"]:
        return JSONResponse({"ok": False, "error": "ingestion già in corso"}, 409)

    def run():
        _ingest_state.update(running=True, progress="avvio…", report="")
        try:
            def progress(name, i, n):
                _ingest_state["progress"] = f"{i}/{n} — {name}"
            report = ingest(force=force, progress=progress)
            _ingest_state["report"] = report.summary()
            pipeline().orchestrator.invalidate()
        except Exception as e:
            _ingest_state["report"] = f"ERRORE: {e}"
        finally:
            _ingest_state.update(running=False, progress="", ts=time.time())

    background.add_task(run)
    return {"ok": True}


@app.delete("/api/admin/memory")
async def admin_clear_memory():
    long_term.clear_all()
    return {"ok": True}


# ---------------------------------------------------------------------------
# Batch
# ---------------------------------------------------------------------------
class BatchRequest(BaseModel):
    queries: list[str]


@app.post("/api/batch")
async def api_batch(req: BatchRequest):
    from ..batch import render_markdown, run_batch

    results = await run_batch(req.queries)
    return {"results": results, "markdown": render_markdown(results)}


@app.post("/api/batch/file")
async def api_batch_file(file: UploadFile = File(...)):
    from ..batch import load_queries, render_markdown, run_batch

    tmp = get_config().storage_dir / f"batch-{uuid.uuid4().hex[:8]}{Path(file.filename or 'q.txt').suffix}"
    with open(tmp, "wb") as f:
        shutil.copyfileobj(file.file, f)
    try:
        queries = load_queries(tmp)
        results = await run_batch(queries)
        return {"results": results, "markdown": render_markdown(results)}
    finally:
        tmp.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Viewer documenti (i link delle citazioni aprono QUI, offline)
# ---------------------------------------------------------------------------
def _resolve_doc(path: str) -> Path:
    p = (REPO_ROOT / path).resolve()
    manuals_dir = get_config().path("paths.manuals_dir", "documents").resolve()
    allowed = p.is_relative_to(manuals_dir) or p.is_relative_to(REPO_ROOT / "documents")
    if not p.exists() or not allowed:
        raise HTTPException(404, "documento non trovato")
    return p


@app.get("/viewer/pdf/{path:path}")
async def viewer_pdf(path: str):
    # il browser apre il PDF integrato e rispetta l'ancora #page=N
    return FileResponse(_resolve_doc(path), media_type="application/pdf")


@app.get("/viewer/xml/{path:path}", response_class=HTMLResponse)
async def viewer_xml(path: str, dm: str = ""):
    from ..ingestion.xml_s1000d_parser import parse_data_module

    p = _resolve_doc(path)
    parsed = parse_data_module(p)
    rows = []
    for b in parsed.blocks:
        cls = {"sicurezza": "safety", "passo": "step", "prelim": "prelim"}.get(b.kind, "text")
        rows.append(f'<div class="{cls}">{_esc(b.text)}</div>')
    html = f"""<!doctype html><html lang="it"><head><meta charset="utf-8">
<title>{_esc(parsed.title or p.name)}</title><style>
body{{font-family:system-ui,sans-serif;max-width:60rem;margin:2rem auto;padding:0 1rem;line-height:1.5}}
h1{{font-size:1.3rem}} .meta{{color:#555;font-size:.9rem;margin-bottom:1.5rem}}
.safety{{background:#fff3cd;border-left:5px solid #d9534f;padding:.6rem;margin:.6rem 0;font-weight:600}}
.step{{border-left:3px solid #0a6cbd;padding:.4rem .6rem;margin:.4rem 0}}
.prelim{{border-left:3px solid #999;padding:.4rem .6rem;margin:.4rem 0;background:#f7f7f7}}
.text{{margin:.5rem 0}}</style></head><body>
<h1>{_esc(parsed.title or p.name)}</h1>
<div class="meta">dmCode: <code>{_esc(parsed.dmcode or dm or "—")}</code> —
assyCode: <code>{_esc(parsed.assycode or "—")}</code> —
infoCode: <code>{_esc(parsed.infocode or "—")}</code><br>
techName: {_esc(parsed.techname or "—")} — infoName: {_esc(parsed.infoname or "—")}</div>
{''.join(rows)}</body></html>"""
    return HTMLResponse(html)


def _esc(s: str) -> str:
    return (s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))


# ---------------------------------------------------------------------------
# UI statica
# ---------------------------------------------------------------------------
@app.get("/", response_class=HTMLResponse)
async def index():
    ui = get_config().path("paths.ui_dir", "docmentor/ui") / "index.html"
    if not ui.exists():
        return HTMLResponse("<h1>DocMentor</h1><p>UI non trovata.</p>")
    return HTMLResponse(ui.read_text(encoding="utf-8"))
