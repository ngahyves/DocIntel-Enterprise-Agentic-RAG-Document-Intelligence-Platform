import time

from fastapi import APIRouter, Depends, HTTPException
from app.security import verify_api_key
from src.rag.guardrails import check_and_sanitize_input

from app import state
from app.metrics import RAG_ABSTENTIONS, RAG_CALLS, RETRIEVAL_LATENCY
from app.schemas import (
    AnswerRequest,
    AnswerResponse,
    ChunkResult,
    CitationItem,
    SearchRequest,
    SearchResponse,
)
from src.common.logger import Logger
from src.rag.generator import answer_question

log = Logger(__name__)
router = APIRouter(
    tags=["rag"],
    dependencies=[Depends(verify_api_key)],
)


# ─── POST /search ──
@router.post(
    "/search",
    response_model=SearchResponse,
    summary="Retrieve top-k chunks (no LLM)",
    description=(
        "Pure retrieval: returns the top-k chunks matching the query, with scores. "
        "No LLM is called — use this to debug what `/answer` sees before generation."
    ),
    responses={
        200: {"description": "Search executed (results may be empty)"},
        503: {"description": "Retriever not loaded"},
    },
)
def search(request: SearchRequest) -> SearchResponse:
    if state.retriever is None:
        raise HTTPException(503, "Retriever not loaded")

    t0 = time.perf_counter()
    chunks, _ = state.retriever.retrieve(
        request.query,
        top_k=request.top_k,
        corpus=request.corpus,
    )
    latency_ms = (time.perf_counter() - t0) * 1000
    RETRIEVAL_LATENCY.labels(retriever="hybrid_rerank").observe(latency_ms / 1000)

    results = [
        ChunkResult(
            chunk_id=c.chunk_id,
            doc_id=c.doc_id,
            content=c.content,
            score=c.score,
            chunk_type=c.chunk_type,
            section_title=c.section_title,
            page_start=c.page_start,
            page_end=c.page_end,
        )
        for c in chunks
    ]
    return SearchResponse(query=request.query, results=results, latency_ms=round(latency_ms, 1))


# ─── POST /answer ──

@router.post(
    "/answer",
    response_model=AnswerResponse,
    summary="Retrieve + generate a cited answer",
    description=(
        "Full RAG: retrieval + LLM generation with inline `[N]` citations. "
        "If the context does not contain the answer, returns `abstained=true`."
    ),
    responses={
        200: {"description": "Answer generated (or abstained)"},
        503: {"description": "Retriever not loaded"},
        500: {"description": "LLM call failed"},
    },
)
def answer(request: AnswerRequest, body: AnswerRequest) -> AnswerResponse:
    if state.retriever is None:
        raise HTTPException(503, "Retriever not loaded")

    log.info(f">>> /answer query={request.query!r} corpus={request.corpus}")
    check = check_and_sanitize_input(body.query)
    if not check.allowed:
        raise HTTPException(400, check.reason)

    RAG_CALLS.inc()
    t0 = time.perf_counter()
    try:
        result = answer_question(
            query=check.sanitized_query,
            retriever=state.retriever,
            top_k=request.top_k,
            corpus=request.corpus,
        )
    except Exception as e:
        raise HTTPException(500, f"Generation failed: {e}")
    latency_ms = (time.perf_counter() - t0) * 1000

    chunk_ids = [c["chunk_id"] for c in result.citations]
    log.info(f">>> /answer chunks_cited={chunk_ids} abstained={result.abstained}")

    if result.abstained:
        RAG_ABSTENTIONS.inc()

    return AnswerResponse(
        query=request.query,
        answer=result.answer,
        citations=[
            CitationItem(
                index=c["index"],
                chunk_id=c["chunk_id"],
                section_title=c.get("section_title"),
                page_start=c.get("page_start"),
                page_end=c.get("page_end"),
            )
            for c in result.citations
        ],
        abstained=result.abstained,
        latency_ms=round(latency_ms, 1),
    )