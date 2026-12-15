"""HTTP contract for the API. Does not mirror internal domain objects (ParsedDocument, RetrievedChunk).
Heavy internal fields (raw_text, sections, ground_truth) are never exposed."""

from datetime import datetime
from enum import Enum # Avoid status errors
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class DocumentStatus(str, Enum):
    """Mirror of the CHECK constraint on `ingested_documents.status`."""

    INGESTED = "ingested"
    PARSED = "parsed"
    CLASSIFIED = "classified"
    CHUNKED = "chunked"
    INDEXED = "indexed"
    REQUIRES_REVIEW = "requires_review"
    FAILED = "failed"
    REJECTED= "rejected"


# ─── System ─────────────────────────
class HealthChecks(BaseModel):
    database: bool
    retriever: bool
    parser: bool
    classifier: bool
    ingestor: bool
    indexer: bool


class HealthResponse(BaseModel):
    status: Literal["healthy", "degraded", "unhealthy"]
    checks: HealthChecks
    version: str = "1.0.0"


class ErrorResponse(BaseModel):
    detail: str
    error_code: str | None = None


# ─── Documents ───
class DocumentIngestResponse(BaseModel):
    """Immediate response after POST /documents (202 Accepted, background processing).
    The client should poll GET /documents/{doc_id} until status='indexed'."""

    doc_ids: list[str] = Field(..., description="IDs of the ingested documents. Multiple IDs if the file "
                    "contained several documents (e.g. multi-section PDF).",
        examples=[["inference_test_invoice"]])
    
    status: DocumentStatus = Field(DocumentStatus.INGESTED,
        description="Initial status after INSERT — always `parsed` for a new upload.",
        examples=["parsed"])

class ClassifyResponse(BaseModel):
    """Response from POST /classify — stateless inference with no database persistence."""
    category: str = Field(..., description="Predicted document category", examples=["financial"])

    confidence: float = Field(..., ge=0.0, le=1.0,
        description="Calibrated confidence score (0-1). Below 0.80 → auto_route=False.",
        examples=[0.91])
    
    auto_route: bool = Field(...,description="True if confidence >= 0.80 (threshold from model config)."
                    "False means the document needs manual review.",
        examples=[True])
    
    parse_method: str = Field(..., description="Parser used to extract text from the file",
        examples=["pymupdf_native", "rapidocr", "openpyxl_excel_parser"])
    
    n_chars: int = Field(...,ge=0, description="Number of characters in the normalized text",
        examples=[4823])


class DocumentResponse(BaseModel):
    """View of an ingested document: lifecycle status and metadata without raw text."""

    model_config = ConfigDict(from_attributes=True)

    doc_id: str
    source_dataset: str
    sub_category: str | None = None
    file_name: str
    file_format: str
    category: str | None = None
    confidence: float | None = None
    status: DocumentStatus
    parse_method: str
    doc_metadata: dict[str, Any] = Field(default_factory=dict)
    n_chunks: int = Field(0, ge=0, description="Number of chunks stored in the database")
    created_at: datetime
    updated_at: datetime


class DeleteResponse(BaseModel):
    doc_id: str
    deleted: bool
    chunks_deleted: int = Field(ge=0)


# ─── RAG ───
class CitationItem(BaseModel):
    """The citation format after an answer"""
    index: int = Field(ge=1, description="Index of the [N] citation tag in the answer")
    chunk_id: str
    section_title: str | None = None
    page_start: int | None = None
    page_end: int | None = None


class AnswerResponse(BaseModel):
    """The output of the API endpoint POST/answer to the user about a document"""
    query: str
    answer: str
    citations: list[CitationItem] = Field(default_factory=list)
    abstained: bool
    latency_ms: float | None = None


class ChunkResult(BaseModel):
    """A single chunk returned by /search with flattened metadata and no raw JSONB."""

    chunk_id: str
    doc_id: str
    content: str
    score: float
    chunk_type: str
    section_title: str | None = None
    page_start: int | None = None
    page_end: int | None = None


class SearchResponse(BaseModel):
    """The output of the POST/search endpoint"""
    query: str
    results: list[ChunkResult]
    latency_ms: float | None = None

class SearchFilters(BaseModel):
    """Optional SQL WHERE filters passed to the retriever."""
    category: str | None = Field(
        None,
        description="Filter by predicted category",
    )
    source_dataset: str | None = Field(
        None,
        description="Filter by source dataset",
    )
    chunk_type: str | None = Field(
        None,
        description="Filter by chunk type",
    )

class SearchRequest(BaseModel):
    """The format sent by the user to retrieve chunks in POST/search"""
    query: str = Field(..., min_length=3, max_length=500,
        description="Search query in natural language",
        examples=["What was the value recorded on 1983-10-31 in the WRMFNS Federal Reserve dataset?"])
    top_k: int = Field(5, ge=1, le=20,
        description="Number of chunks to return (1-20)", examples=[5])
    corpus: Literal["reference", "production"] = Field("reference",
        description="`reference` = 812 benchmark documents (CORD, Enron, DocLayNet, OCB, FUNSD, Nemotron). "
                    "`production` = your uploaded documents via POST /documents.")


class AnswerRequest(BaseModel):
    """The body of the input sent by the user in the POST/answer endpoint to have a response for a document"""
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "query": "What was the value recorded on 1983-10-31 in the WRMFNS Federal Reserve dataset?",
                "top_k": 5,
                "corpus": "reference",
            }
        }
    )
    query: str = Field(..., min_length=3, max_length=500,
        description="User question in natural language",
        examples=["What was the value recorded on 1983-10-31 in the WRMFNS Federal Reserve dataset?"])
    top_k: int = Field(5, ge=1, le=20,
        description="Number of chunks to retrieve before generation (1-20)", examples=[5])
    corpus: Literal["reference", "production"] = Field("reference",
        description="`reference` = 812 benchmark documents (CORD, Enron, DocLayNet, OCB, FUNSD, Nemotron). "
                    "`production` = your uploaded documents via POST /documents.")
    
# ─── Agents ────
class ResearchAgentRequest(BaseModel):
    """Body for POST /agents/research — multi-step research over the indexed corpus."""
    query: str = Field(
        ...,
        min_length=3,
        max_length=500,
        description="Complex question to decompose and answer",
        examples=["Which business simulation game was developed by David Mullich in 1980, and how do you use CRTDUPOBJ?"],
    )
    corpus: Literal["reference", "production"] = Field(
        "reference",
        description="`reference` = benchmark corpus, `production` = uploaded documents",
    )
    top_k: int = Field(
        5,
        ge=1,
        le=10,
        description="Chunks to retrieve per sub-query (1-10)",
        examples=[5],
    )


class ChunkUsedItem(BaseModel):
    """A chunk passed to the research agent's LLM, with its reranker score."""
    chunk_id: str
    score: float
    chunk_type: str


class ResearchAgentResponse(BaseModel):
    """Result of the multi-step research agent: decomposed queries, answer, and execution trace."""
    query: str
    sub_queries: list[str] = Field(
        ...,
        description="Sub-queries generated by the planner (1 to 3)",
    )
    answer: str
    citations: list[CitationItem] = Field(default_factory=list)
    abstained: bool
    max_score: float = Field(
        ...,
        description="Highest reranker score among retrieved chunks (gate threshold is 0.35)",
    )
    chunks_used: list[ChunkUsedItem] = Field(default_factory=list)
    steps: list[str] = Field(
        ...,
        description="Node-by-node execution trace (decompose, retrieve, generate/abstain)",
    )
    latency_ms: float


class RouteAgentResponse(BaseModel):
    """Result of the document routing agent (auto-routed or paused for HITL review)."""
    thread_id: str = Field(
        ...,
        description="LangGraph thread ID — pass this to /agents/resume to apply a human decision",
    )
    doc_id: str
    file_name: str
    category: str | None = None
    confidence: float | None = None
    status: str = Field(
        ...,
        description="One of: requires_review, indexed, rejected, failed",
        examples=["requires_review"],
    )
    requires_human_review: bool = Field(
        ...,
        description="True if the workflow is paused waiting for a human decision",
    )
    review_payload: dict[str, Any] | None = Field(
        None,
        description="When paused: preview, predicted category, confidence, allowed actions",
    )
    steps: list[str] = Field(default_factory=list)
    latency_ms: float


class ResumeAgentRequest(BaseModel):
    """Body for POST /agents/resume — apply a human decision to a paused HITL workflow."""
    thread_id: str = Field(
        ...,
        description="thread_id returned by POST /agents/route",
        examples=["route_invoice_1797192215429"],
    )
    action: Literal["approve", "correct", "reject"] = Field(
        ...,
        description=(
            "`approve` = accept the prediction, index as-is; "
            "`correct` = replace category (requires `category`), then index; "
            "`reject` = mark as rejected, never index"
        ),
    )
    category: str | None = Field(
        None,
        description="Required when action='correct'. Must be one of the model's labels.",
        examples=["financial"],
    )


class PendingReviewItem(BaseModel):
    """A document waiting for human review."""
    doc_id: str
    file_name: str
    category: str | None = None
    confidence: float | None = None
    updated_at: datetime


class PendingReviewsResponse(BaseModel):
    """Result of GET /agents/pending-reviews."""
    count: int
    items: list[PendingReviewItem]