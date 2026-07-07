"""Test del batch runner e degli endpoint API (chat SSE, admin, viewer)."""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest


def test_batch_report_files(env, tmp_path):
    from docmentor.batch import run_batch_files

    qfile = tmp_path / "queries.txt"
    qfile.write_text(
        "Qual è la procedura di accensione della DWALU?\n"
        "Mi dici le manutenzioni associate a DWALU?\n"
        "Qual è la capitale della Francia?\n",
        encoding="utf-8",
    )
    out = run_batch_files(qfile, tmp_path / "collaudo", fresh_memory_each=True)
    results = out["results"]
    assert len(results) == 3
    assert results[0]["n_citations"] >= 1
    assert results[2]["out_of_kb"] is True
    md = (tmp_path / "collaudo.report.md").read_text(encoding="utf-8")
    assert "Report batch" in md and "t_total" in md
    csv_text = (tmp_path / "collaudo.report.csv").read_text(encoding="utf-8")
    assert "grounded_ratio" in csv_text.splitlines()[0]


def test_batch_loads_csv_and_json(env, tmp_path):
    from docmentor.batch import load_queries

    c = tmp_path / "q.csv"
    c.write_text("query\ncome si accende?\ncome si spegne?\n", encoding="utf-8")
    assert load_queries(c) == ["come si accende?", "come si spegne?"]
    j = tmp_path / "q.json"
    j.write_text(json.dumps({"queries": ["a?", {"query": "b?"}]}), encoding="utf-8")
    assert load_queries(j) == ["a?", "b?"]


@pytest.fixture()
def client(env):
    from docmentor.api.app import app

    transport = httpx.ASGITransport(app=app)
    return httpx.AsyncClient(transport=transport, base_url="http://test")


def test_chat_sse_stream(env, client):
    async def run():
        async with client as c:
            async with c.stream("POST", "/api/chat", json={
                "message": "Come si accende la DWALU?",
                "session_id": "api-e2e",
            }) as resp:
                assert resp.status_code == 200
                events = []
                async for line in resp.aiter_lines():
                    if line.startswith("data:"):
                        events.append(json.loads(line[5:]))
        return events

    events = asyncio.run(run())
    types = {e["type"] for e in events}
    assert {"token", "sources", "done"} <= types
    answer = "".join(e["text"] for e in events if e["type"] == "token")
    assert "Fonte:" in answer
    sources = next(e for e in events if e["type"] == "sources")["sources"]
    assert sources and sources[0]["link"].startswith("/viewer/")


def test_admin_status_and_viewer(env, client):
    async def run():
        async with client as c:
            st = (await c.get("/api/admin/status")).json()
            assert {"Aviazione", "Automotive"} <= set(st["macroaree"])
            # viewer XML: apre il data module con i suoi metadati
            path = next(d["path"] for d in st["documents"]
                        if d["formato"] == "xml" and "131A" in d["path"])
            r = await c.get(f"/viewer/xml/{path}")
            assert r.status_code == 200
            assert "Procedura di accensione" in r.text
            assert "infoCode" in r.text
            # path traversal negato
            r = await c.get("/viewer/pdf/../../etc/passwd")
            assert r.status_code == 404

    asyncio.run(run())
