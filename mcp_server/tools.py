"""MCP tool implementations. Each function imports the existing project services
and returns JSON-serializable dicts. Kept separate from server.py so they can be
tested in pure Python without starting the MCP server."""

import contextlib
import sys
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from sqlalchemy import text

load_dotenv()

from app import state
from src.common.database import engine
from src.common.logger import Logger

log = Logger(__name__)

# Files can only be ingested from inside this directory.
# Any path outside is rejected (prevents reading /etc/passwd, SSH keys, etc.).
UPLOAD_DIR = Path("data/uploads").resolve()


def _ensure_init() -> None:
    """Lazy-load models. Re-run init() until the retriever is actually available."""
    if state.retriever is None:
        with contextlib.redirect_stdout(sys.stderr):
            state.init()
    if state.retriever is None:
        status = state.get_ready_status()
        raise RuntimeError(f"Retriever failed to load — component status: {status}")


def _validate_file_path(file_path: str) -> Path:
    """Resolve the path and verify it lives inside UPLOAD_DIR."""
    resolved = Path(file_path).resolve()
    try:
        resolved.relative_to(UPLOAD_DIR)
    except ValueError:
        raise ValueError(f"file_path must be inside {UPLOAD_DIR}. Got: {resolved}")
    if not resolved.exists():
        raise FileNotFoundError(f"File not found: {resolved}")
    if not resolved.is_file():
        raise ValueError(f"Not a regular file: {resolved}")
    return resolved


# ─── Tool 1: classify_document ───────────────────────────────────────────
def classify_document(text: str) -> dict[str, Any]:
    """Classify a text into one of: financial, administrative, operational, knowledge_reference.
    Returns category, confidence (0-1), auto_route (True if confidence >= 0.80), and probabilities."""
    _ensure_init()
    if not text or not text.strip():
        raise ValueError("text must not be empty")

    with contextlib.redirect_stdout(sys.stderr):
        pred = state.classifier.classifier.predict(text.strip(), is_normalized=False)

    return {
        "category": pred["category"],
        "confidence": round(pred["confidence"], 4),
        "auto_route": pred["auto_route"],
        "probabilities": pred.get("probabilities", {}),
    }


# ─── Tool 2: search_documents ────────────────────────────────────────────
def search_documents(
    query: str,
    corpus: str = "reference",
    top_k: int = 5,
) -> list[dict[str, Any]]:
    """Retrieve the top-k chunks matching a query. Returns chunk_id, doc_id, content
    (truncated to 500 chars), score, chunk_type, and section_title."""
    _ensure_init()
    if corpus not in ("reference", "production"):
        raise ValueError("corpus must be 'reference' or 'production'")
    if not 1 <= top_k <= 20:
        raise ValueError("top_k must be between 1 and 20")

    with contextlib.redirect_stdout(sys.stderr):
        chunks, _ = state.retriever.retrieve(query, top_k=top_k, corpus=corpus)

    return [
        {
            "chunk_id": c.chunk_id,
            "doc_id": c.doc_id,
            "content": c.content[:500] + ("..." if len(c.content) > 500 else ""),
            "score": round(c.score, 4),
            "chunk_type": c.chunk_type,
            "section_title": c.section_title,
        }
        for c in chunks
    ]


# ─── Tool 3: answer_question ─────────────────────────────────────────────
def answer_question(
    query: str,
    corpus: str = "reference",
    top_k: int = 5,
) -> dict[str, Any]:
    """Answer a question with a cited response. Returns answer, citations, and abstained flag.
    When abstained=True, the answer is 'Information not found in the provided documents.'"""
    _ensure_init()
    if corpus not in ("reference", "production"):
        raise ValueError("corpus must be 'reference' or 'production'")

    from src.rag.generator import answer_question as _answer

    with contextlib.redirect_stdout(sys.stderr):
        result = _answer(query, state.retriever, top_k=top_k, corpus=corpus)

    return {
        "answer": result.answer,
        "citations": result.citations,
        "abstained": result.abstained,
    }


# ─── Tool 4: ingest_document ─────────────────────────────────────────────
def ingest_document(file_path: str) -> dict[str, Any]:
    """Ingest a file from the uploads directory: parse, classify, and index if confident.
    Returns doc_id, status, category, confidence, and whether the document is searchable."""
    _ensure_init()
    if state.ingestor is None:
        raise RuntimeError("Ingestor not loaded")

    validated = _validate_file_path(file_path)
    with contextlib.redirect_stdout(sys.stderr):
        saved = state.ingestor.ingest_file(str(validated))
        if not saved:
            raise ValueError(f"No readable document extracted from {validated.name}")

        doc_id = saved[0]["doc_id"]

        # Classify
        preds = state.classifier.classify_documents([doc_id])
        pred = preds[0] if preds else {
            "category": None,
            "confidence": 0.0,
            "auto_route": False,
            "status": "parsed",
        }

        # Index only if auto-routed
        indexed = False
        if pred["auto_route"] and state.indexer is not None:
            try:
                state.indexer.index_corpus(corpus="production", doc_ids=[doc_id])
                with engine.begin() as conn:
                    conn.execute(
                        text("UPDATE ingested_documents SET status='indexed', updated_at=NOW() WHERE doc_id=:id"),
                        {"id": doc_id},
                    )
                indexed = True
            except Exception as e:
                log.error(f"Indexing failed for {doc_id}: {e}")
                with engine.begin() as conn:
                    conn.execute(
                        text("UPDATE ingested_documents SET status='failed', updated_at=NOW() WHERE doc_id=:id"),
                        {"id": doc_id},
                    )

    return {
        "doc_id": doc_id,
        "file_name": saved[0]["file_name"],
        "category": pred["category"],
        "confidence": round(pred["confidence"], 4) if pred["confidence"] else 0.0,
        "status": "indexed" if indexed else pred["status"],
        "indexed": indexed,
        "searchable": indexed,
        "note": (
            "Document is searchable with corpus='production'"
            if indexed
            else "Document requires human review. Use POST /agents/resume via the REST API."
        ),
    }
