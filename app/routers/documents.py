import tempfile
from pathlib import Path

from fastapi import APIRouter, BackgroundTasks, Depends, File, HTTPException, UploadFile
from app.security import verify_api_key

from sqlalchemy import text

from app import state #heavy dependencies
from app.schemas import (
    ClassifyResponse,
    DeleteResponse,
    DocumentIngestResponse,
    DocumentResponse,
    DocumentStatus,
)
from src.common.database import engine
from src.common.logger import Logger
from src.preprocessing.text_normalizer import TextNormalizer

log = Logger(__name__)
router = APIRouter(
    tags=["documents"],
    dependencies=[Depends(verify_api_key)],
)
_normalizer = TextNormalizer()


def _save_upload(file: UploadFile, content: bytes) -> Path:
    suffix = Path(file.filename).suffix
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(content)
        return Path(tmp.name)


# ─── POST /classify ───
@router.post(
    "/classify",
    response_model=ClassifyResponse,
    summary="Preview classification (no database write)",
    description=(
        "Upload a file, parse it, normalize the text, and return the predicted category. "
        "**Nothing is persisted** — use `POST /documents` for full ingestion.\n\n"
        "**Pipeline**: route → parse → normalize → DistilBERT ONNX\n\n"
        "**Use this endpoint to**:\n"
        "- Test whether a new file type is correctly parsed\n"
        "- Check the classifier confidence before committing a file to the database\n"
        "- Debug why a document ends up in `requires_review`\n\n"
        "**Supported formats**: pdf, png/jpg, xlsx, json/xml/yaml, eml, txt"
    ),
    response_description="Predicted category, calibrated confidence, and routing decision",
    responses={
        200: {"description": "Classification successful"},
        400: {"description": "No text extracted or empty after normalization"},
        500: {"description": "Parsing or classification failure"},
        503: {"description": "Parser or classifier not loaded in `state`"},
    },
)

async def classify(file: UploadFile = File(...)) -> ClassifyResponse:
    if state.parser_router is None or state.classifier is None:
        raise HTTPException(503, "Parser or classifier not loaded")

    tmp_path = _save_upload(file, await file.read())
    try:
        docs = state.parser_router.route_file(tmp_path)
        if not docs:
            raise HTTPException(400, "No document parsed")
        parsed = docs[0]

        clean_text = _normalizer.normalize(parsed.text)
        if not clean_text:
            raise HTTPException(400, "Empty text after normalization")

        pred = state.classifier.classifier.predict(clean_text, is_normalized=True)

        return ClassifyResponse(
            category=pred["category"],
            confidence=pred["confidence"],
            auto_route=pred["auto_route"],
            parse_method=parsed.parse_method,
            n_chars=len(clean_text),
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(500, f"Processing failed: {e}")
    finally:
        tmp_path.unlink(missing_ok=True)


# ─── POST /documents ────
@router.post(
    "/documents",
    status_code=202,
    response_model=DocumentIngestResponse,
    summary="Ingest a file into the database (async pipeline)",
    description=(
        "Full ingestion: parse → normalize → **INSERT** into `ingested_documents` with "
        "`status='parsed'`.\n\n"
        "Classification, chunking, and embedding then run **in the background**. "
        "The response returns immediately with `202 Accepted`.\n\n"
        "**Background pipeline**:\n"
        "1. `classify_documents()` → `status='classified'` or `'requires_review'`\n"
        "2. If `auto_route=True`: chunk + embed → `status='indexed'`\n"
        "3. If `auto_route=False`: **stops at `requires_review`** (no pollution of the RAG index)\n\n"
        "**Polling**: use `GET /documents/{doc_id}` until `status` is `indexed` or `requires_review`.\n\n"
        "**Isolation**: writes only to `ingested_documents` and `document_chunks` "
        "(`corpus='production'`). The benchmark corpus (`reference_documents`) is never touched."
    ),
    response_description="List of created doc_ids and initial status (`parsed`)",
    responses={
        202: {"description": "File accepted, pipeline running in background"},
        400: {"description": "No document ingested"},
        500: {"description": "Parsing, normalization, or database error"},
        503: {"description": "Ingestor not loaded in `state`"},
    },
)
async def create_document(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
) -> DocumentIngestResponse:
    if state.ingestor is None:
        raise HTTPException(503, "Ingestor not loaded")

    tmp_path = _save_upload(file, await file.read())
    try:
        saved = state.ingestor.ingest_file(tmp_path, original_name=file.filename)
    except Exception as e:
        raise HTTPException(500, f"Ingestion failed: {e}")
    finally:
        tmp_path.unlink(missing_ok=True)

    if not saved:
        raise HTTPException(400, "No document ingested")

    doc_ids = [item["doc_id"] for item in saved]
    background_tasks.add_task(process_document, doc_ids)

    return DocumentIngestResponse(doc_ids=doc_ids, status=DocumentStatus.PARSED)


def process_document(doc_ids: list[str]) -> None:
    """Background pipeline: classify → chunk → embed → index. Idempotent.
    Marks `failed` on any exception."""
    try:
        state.classifier.classify_documents(doc_ids)

        with engine.connect() as conn:
            rows = conn.execute(
                text("SELECT doc_id, auto_route FROM ingested_documents WHERE doc_id = ANY(:ids)"),
                {"ids": doc_ids},
            ).all()
        to_index = [r.doc_id for r in rows if r.auto_route]

        if not to_index:
            log.info(f"No document to index (all requires_review): {doc_ids}")
            return

        with engine.begin() as conn:
            conn.execute(
                text("UPDATE ingested_documents SET status='chunked', updated_at=NOW() WHERE doc_id = ANY(:ids)"),
                {"ids": to_index},
            )

        state.indexer.index_corpus(corpus="production", doc_ids=to_index)

        with engine.begin() as conn:
            conn.execute(
                text("UPDATE ingested_documents SET status='indexed', updated_at=NOW() WHERE doc_id = ANY(:ids)"),
                {"ids": to_index},
            )
        log.info(f"Indexed {len(to_index)} document(s)")
    except Exception as e:
        log.error(f"process_document failed for {doc_ids}: {e}")
        with engine.begin() as conn:
            conn.execute(
                text("UPDATE ingested_documents SET status='failed', updated_at=NOW() WHERE doc_id = ANY(:ids)"),
                {"ids": doc_ids},
            )


# ─── GET /documents/{doc_id} ─────
@router.get(
    "/documents/{doc_id}",
    response_model=DocumentResponse,
    summary="Get document status and metadata",
    description=(
        "Returns the current status and metadata of an ingested document, "
        "plus the number of chunks in `document_chunks`.\n\n"
        "**Status lifecycle**:\n"
        "- `parsed` → ingestion done, classification pending\n"
        "- `classified` → classification done, chunking pending\n"
        "- `chunked` → chunking in progress (transient, guard against crashes)\n"
        "- `indexed` → ready for `/answer` queries\n"
        "- `requires_review` → confidence < 0.80, awaiting human review\n"
        "- `failed` → error during background pipeline, check server logs\n\n"
        "**Polling pattern**: after `POST /documents`, call this endpoint every 2-5 seconds "
        "until `status` is `indexed` or `requires_review`."
    ),
    response_description="Document metadata, status, and chunk count",
    responses={
        200: {"description": "Document found"},
        404: {"description": "Document not found"},
    },
)
def get_document(doc_id: str) -> DocumentResponse:
    with engine.connect() as conn:
        row = conn.execute(
            text("""
                SELECT d.*,
                       (SELECT COUNT(*) FROM document_chunks
                        WHERE ingested_doc_id = d.doc_id) AS n_chunks
                FROM ingested_documents d
                WHERE d.doc_id = :id
            """),
            {"id": doc_id},
        ).mappings().first()

    if row is None:
        raise HTTPException(404, f"Document not found: {doc_id}")

    return DocumentResponse(**dict(row))


# ─── DELETE /documents/{doc_id} ────
@router.delete(
    "/documents/{doc_id}",
    response_model=DeleteResponse,
    summary="Delete a document and its chunks",
    description=(
        "Deletes the document from `ingested_documents`. Associated chunks in "
        "`document_chunks` are removed automatically by `ON DELETE CASCADE`.\n\n"
        "**Irreversible.** To re-add the document, re-upload via `POST /documents`."
    ),
    response_description="Deletion confirmation with count of removed chunks",
    responses={
        200: {"description": "Document and its chunks deleted"},
        404: {"description": "Document not found"},
    },
)
def delete_document(doc_id: str) -> DeleteResponse:
    with engine.begin() as conn:
        chunks = conn.execute(
            text("SELECT COUNT(*) FROM document_chunks WHERE ingested_doc_id = :id"),
            {"id": doc_id},
        ).scalar() or 0

        result = conn.execute(
            text("DELETE FROM ingested_documents WHERE doc_id = :id"),
            {"id": doc_id},
        )
        if result.rowcount == 0:
            raise HTTPException(404, f"Document not found: {doc_id}")

    return DeleteResponse(doc_id=doc_id, deleted=True, chunks_deleted=chunks)