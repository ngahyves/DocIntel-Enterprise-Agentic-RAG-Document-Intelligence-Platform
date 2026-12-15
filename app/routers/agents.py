import shutil
import tempfile
import uuid
from typing import Any, Literal
from pathlib import Path

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile

from app import state
from app.schemas import (
    PendingReviewsResponse,
    ResearchAgentRequest,
    ResearchAgentResponse,
    ResumeAgentRequest,
    RouteAgentResponse,
)
from app.security import verify_api_key

router = APIRouter(
    tags=["agents"],
    dependencies=[Depends(verify_api_key)],
)


# ─── POST /agents/research ──────────────────────────────────────────────
@router.post(
    "/agents/research",
    response_model=ResearchAgentResponse,
    summary="Multi-step research agent",
    description=(
        "Answers complex questions by decomposing them into sub-queries, retrieving chunks "
        "for each sub-query, gating on the best reranker score (threshold 0.35), and generating "
        "a cited answer. If the best score is below the threshold, returns an abstention without "
        "calling the LLM.\n\n"
        "**Use this endpoint for**: comparison questions, multi-topic questions, or any query "
        "where a single retrieval may miss part of the answer.\n\n"
        "**Response includes** `sub_queries`, `steps` (node-by-node trace), and `chunks_used` "
        "for full observability."
    ),
    responses={
        200: {"description": "Agent ran to completion (answer or abstention)"},
        500: {"description": "Agent execution failed"},
        503: {"description": "Research agent not loaded"},
    },
)
def research(request: ResearchAgentRequest) -> ResearchAgentResponse:
    if state.research_agent is None:
        raise HTTPException(503, "Research agent not loaded")

    try:
        result = state.research_agent.run(
            request.query,
            corpus=request.corpus,
            top_k=request.top_k,
        )
    except Exception as e:
        raise HTTPException(500, f"Research agent failed: {e}")

    return ResearchAgentResponse(**result)


# ─── POST /agents/route ─────────────────────────────────────────────────
@router.post(
    "/agents/route",
    response_model=RouteAgentResponse,
    summary="Route a document (ingest → classify → HITL or index)",
    description=(
        "Full ingestion pipeline with confidence-based routing:\n"
        "1. Ingest file into `ingested_documents` (status='parsed')\n"
        "2. Classify with ONNX classifier\n"
        "3. If confidence ≥ threshold → index immediately (`status='indexed'`)\n"
        "4. If confidence < threshold → **pause for HITL** (`status='requires_review'`). "
        "The response includes a `thread_id` and a `review_payload` with the prediction, "
        "confidence, text preview, and allowed actions.\n\n"
        "**⚠️ HITL requires the same process**: to resume a paused workflow, call "
        "`POST /agents/resume` **before restarting uvicorn** (LangGraph state is in RAM).\n\n"
        "**To close a paused workflow**, call `/agents/resume` with `action='approve'`, "
        "`'correct'`, or `'reject'`."
    ),
    responses={
        200: {"description": "Pipeline completed (indexed) or paused (requires_review)"},
        500: {"description": "Ingestion, classification, or indexing failed"},
        503: {"description": "Routing agent not loaded"},
    },
)
async def route(file: UploadFile = File(...)) -> RouteAgentResponse:
    if state.routing_agent is None:
        raise HTTPException(503, "Routing agent not loaded")

    # Save the upload to a temp file with its ORIGINAL filename (sanitized)
    # so that doc_id and thread_id are human-readable instead of tmpXXXX
    safe_name = Path(file.filename).name or "upload"
    unique_dir = Path(tempfile.gettempdir()) / "doc_intel_agent" / uuid.uuid4().hex[:8]
    unique_dir.mkdir(parents=True, exist_ok=True)
    tmp_path = unique_dir / safe_name
    tmp_path.write_bytes(await file.read())

    try:
        result = state.routing_agent.start(str(tmp_path))
    except Exception as e:
        raise HTTPException(500, f"Routing agent failed: {e}")
    finally:
        shutil.rmtree(unique_dir, ignore_errors=True)

    return RouteAgentResponse(**result)


# ─── POST /agents/resume ────────────────────────────────────────────────
@router.post(
    "/agents/resume",
    response_model=RouteAgentResponse,
    summary="Resume a paused HITL workflow",
    description=(
        "Applies a human decision to a workflow that was paused by `POST /agents/route`:\n\n"
        "- **`approve`** — accepts the predicted category, indexes the document "
        "(`status='indexed'`)\n"
        "- **`correct`** — replaces the category with the provided `category`, then indexes "
        "(`status='indexed'`). The new category is applied before chunking, so the resulting "
        "chunks inherit the corrected category.\n"
        "- **`reject`** — marks the document as `rejected`; it is **never indexed** and will "
        "never appear in `/search` or `/answer` results.\n\n"
        "**⚠️ `thread_id` must still exist in memory**: if uvicorn was restarted between "
        "`/agents/route` and this call, the workflow is lost and the call returns 500."
    ),
    responses={
        200: {"description": "Workflow resumed and finished"},
        400: {"description": "`category` is required when `action='correct'`"},
        500: {"description": "Resume failed (thread not found or internal error)"},
        503: {"description": "Routing agent not loaded"},
    },
)
def resume(request: ResumeAgentRequest) -> RouteAgentResponse:
    if state.routing_agent is None:
        raise HTTPException(503, "Routing agent not loaded")

    if request.action == "correct" and not request.category:
        raise HTTPException(400, "category is required when action='correct'")

    try:
        result = state.routing_agent.resume(
            request.thread_id,
            action=request.action,
            category=request.category,
        )
    except Exception as e:
        raise HTTPException(500, f"Resume failed: {e}")

    return RouteAgentResponse(**result)


# ─── GET /agents/pending-reviews ────────────────────────────────────────
@router.get(
    "/agents/pending-reviews",
    response_model=PendingReviewsResponse,
    summary="List documents waiting for human review",
    description=(
        "Returns all documents with `status='requires_review'`, ordered by most recent "
        "update first. Each item includes `doc_id`, `file_name`, `category`, `confidence`, "
        "and `updated_at`.\n\n"
        "**`MemorySaver` is volatile**: items listed here were persisted to the DB by the "
        "routing agent, but their LangGraph `thread_id` only survives while the server runs. "
        "Restarting uvicorn will lose the ability to `/agents/resume` old items — they remain "
        "in `requires_review` as an audit trail but cannot be closed.\n\n"
        "**To close a review**, use `POST /agents/resume` with the `thread_id` from the "
        "original `/agents/route` response."
    ),
    responses={
        200: {"description": "List of pending reviews (may be empty)"},
        503: {"description": "Routing agent not loaded"},
    },
)
def pending_reviews() -> PendingReviewsResponse:
    if state.routing_agent is None:
        raise HTTPException(503, "Routing agent not loaded")

    items = state.routing_agent.list_pending_reviews()
    return PendingReviewsResponse(count=len(items), items=items)