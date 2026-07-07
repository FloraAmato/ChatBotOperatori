"""Indicizzazione della base di conoscenza (tutta in fase di ingestion,
mai a runtime).

* idempotente e incrementale: re-indicizza solo i file nuovi o modificati
  (confronto su hash del contenuto);
* parallelizzata per file (thread pool: il parsing PDF rilascia il GIL in
  MuPDF, l'I/O domina comunque);
* produce: chunk + FTS5 (lessicale), vettori per collection (denso),
  tabella di lookup dei codici S1000D (strutturato);
* al termine incrementa la corpus_version, invalidando le cache di
  retrieval e delle risposte.
"""

from __future__ import annotations

import hashlib
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, List, Optional

from ..agents.schemas import ChunkMeta
from ..settings import REPO_ROOT, get_config, get_sources
from ..storage import db
from .chunker import chunk_data_module, chunk_pdf_section
from .pdf_parser import parse_pdf
from .xml_s1000d_parser import parse_data_module


@dataclass
class SourceFile:
    macroarea: str
    nome: str
    path: Path
    formato: str  # pdf | xml


@dataclass
class IngestReport:
    processed: List[str] = field(default_factory=list)
    skipped: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)
    n_chunks: int = 0
    seconds: float = 0.0
    per_file_seconds: dict = field(default_factory=dict)

    def summary(self) -> str:
        lines = [
            f"Ingestion completata in {self.seconds:.1f}s — "
            f"{len(self.processed)} file elaborati, {len(self.skipped)} invariati, "
            f"{self.n_chunks} chunk indicizzati.",
        ]
        for f, s in sorted(self.per_file_seconds.items(), key=lambda x: -x[1]):
            lines.append(f"  • {f}: {s:.1f}s")
        for e in self.errors:
            lines.append(f"  ✗ ERRORE: {e}")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Scoperta delle sorgenti: manifest sources.yaml + scansione per cartella
# ---------------------------------------------------------------------------
def discover_sources() -> List[SourceFile]:
    out: List[SourceFile] = []
    seen: set = set()
    for entry in get_sources():
        p = Path(entry["path"])
        if not p.is_absolute():
            p = REPO_ROOT / p
        if not p.exists():
            continue
        out.append(SourceFile(
            macroarea=str(entry.get("macroarea", "Generale")),
            nome=str(entry.get("nome", p.stem.replace("_", " "))),
            path=p,
            formato=str(entry.get("formato", p.suffix.lstrip("."))).lower(),
        ))
        seen.add(p.resolve())
    # organizzazione per cartella: <manuals_dir>/<macroarea>/<file>
    manuals_dir = get_config().path("paths.manuals_dir", "documents")
    if manuals_dir.exists():
        for p in sorted(manuals_dir.rglob("*")):
            if p.suffix.lower() not in (".pdf", ".xml") or p.resolve() in seen:
                continue
            rel = p.relative_to(manuals_dir)
            macro = rel.parts[0] if len(rel.parts) > 1 else "Generale"
            out.append(SourceFile(
                macroarea=macro, nome=p.stem.replace("_", " "),
                path=p, formato=p.suffix.lstrip(".").lower(),
            ))
            seen.add(p.resolve())
    return out


def _file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


# ---------------------------------------------------------------------------
def _parse_source(src: SourceFile) -> List[ChunkMeta]:
    rel = _rel(src.path)
    if src.formato == "pdf":
        parsed = parse_pdf(src.path)
        macro = src.macroarea or parsed.macroarea_hint or "Generale"
        chunks: List[ChunkMeta] = []
        for sec in parsed.sections:
            chunks.extend(chunk_pdf_section(sec, macro, src.nome, rel))
        return chunks
    if src.formato == "xml":
        dm = parse_data_module(src.path)
        dm_ref = dm.dmcode or src.path.stem
        doc_name = src.nome if src.nome != src.path.stem.replace("_", " ") else (dm.title or src.nome)
        return chunk_data_module(dm, src.macroarea, doc_name, rel, dm_ref)
    raise ValueError(f"formato non supportato: {src.formato}")


def ingest(force: bool = False,
           progress: Optional[Callable[[str, int, int], None]] = None) -> IngestReport:
    """Esegue l'ingestion. `progress(file, i, n)` è chiamato per la UI."""
    t0 = time.perf_counter()
    report = IngestReport()
    sources = discover_sources()
    workers = max(1, int(get_config().get("ingestion.parallel_workers", 4)))

    # 1. determina i file da (ri)elaborare
    todo: List[tuple] = []
    for src in sources:
        fhash = _file_hash(src.path)
        if not force and db.document_unchanged(_rel(src.path), fhash):
            report.skipped.append(_rel(src.path))
            continue
        todo.append((src, fhash))

    # 2. parsing in parallelo per file
    def work(item):
        src, fhash = item
        t = time.perf_counter()
        chunks = _parse_source(src)
        return src, fhash, chunks, time.perf_counter() - t

    parsed_results = []
    if todo:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for i, result in enumerate(pool.map(work, todo), start=1):
                parsed_results.append(result)
                if progress:
                    progress(_rel(result[0].path), i, len(todo))

    # 3. scrittura su DB + vettori (sequenziale: SQLite scrive uno alla volta)
    from ..retrieval.embedder import Embedder
    from ..retrieval.hybrid_search import store

    embedder = Embedder.instance()
    for src, fhash, chunks, secs in parsed_results:
        rel = _rel(src.path)
        try:
            row = db.connect().execute(
                "SELECT id FROM documents WHERE path=?", (rel,)).fetchone()
            old_ids: List[int] = []
            if row:
                old_ids = [r["id"] for r in db.connect().execute(
                    "SELECT id FROM chunks WHERE doc_id=?", (row["id"],))]
                db.delete_document_data(row["id"])
            doc_id = db.upsert_document(
                src.macroarea, src.nome, rel, src.formato,
                src.path.stat().st_mtime, fhash)
            ids = db.insert_chunks(doc_id, chunks)

            # lookup S1000D (bidirezionale, per le query strutturate)
            lookup_rows, seen = [], set()
            for c in chunks:
                key = (c.dmcode, c.techname, c.infoname)
                if c.dmcode and key not in seen:
                    seen.add(key)
                    lookup_rows.append({
                        "dmcode": c.dmcode, "assycode": c.assycode,
                        "infocode": c.infocode, "techname": c.techname or c.sistema_strumento,
                        "infoname": c.infoname or c.section,
                        "dm_ref": c.dm_ref, "page": c.page})
            if lookup_rows:
                db.insert_lookup(doc_id, lookup_rows)

            # collection densa per agente documentale (= macroarea o documento)
            per = str(get_config().get("agents.doc_agent_per", "macroarea"))
            collection = src.macroarea if per == "macroarea" else src.nome
            if embedder.available and ids:
                vecs = embedder.encode([c.text[:2000] for c in chunks])
                store().replace_document(collection, old_ids, ids, vecs)
            report.processed.append(rel)
            report.n_chunks += len(ids)
            report.per_file_seconds[rel] = round(secs, 2)
        except Exception as e:  # un file rotto non ferma gli altri
            report.errors.append(f"{rel}: {e}")

    if report.processed:
        db.bump_corpus_version()
        store().invalidate_cache()
    report.seconds = time.perf_counter() - t0
    return report
