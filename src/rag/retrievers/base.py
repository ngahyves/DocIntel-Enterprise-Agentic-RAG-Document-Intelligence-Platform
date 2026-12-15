from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

@dataclass
class RetrievedChunk:
    """Unified search result returned by every retriever."""

    chunk_id: str
    doc_id: str
    chunk_type: str
    section_title: str | None
    page_start: int | None
    page_end: int | None
    content: str
    score: float
    chunk_metadata: dict[str, Any] = field(default_factory=dict)

class BaseRetriever(ABC):
    """Abstract interface implemented by all retrieval strategies."""

    name: str = "base"

    @abstractmethod
    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        corpus: str = "reference",
        filters: dict[str, Any] | None = None,
    ) -> tuple[list[RetrievedChunk], float]:
        """Return (top_k RetrievedChunk results, latency_ms)."""
        raise NotImplementedError

def build_where_clause(corpus: str, filters: dict[str, Any] | None) -> tuple[str, dict[str, Any]]:
    """Build SQL WHERE conditions for corpus, doc_ids, and metadata filters."""
    clauses = ["chunk_type != 'table_global'"]
    params: dict[str, Any] = {}

    # corpus="all" → both corpora. Otherwise filter on the specified one.
    if corpus != "all":
        clauses.append("corpus = :corpus")
        params["corpus"] = corpus

    if filters:
        # doc_ids is a special key (list) passed by the router to restrict to specific documents
        if filters.get("doc_ids"):
            clauses.append("COALESCE(ref_doc_id, ingested_doc_id) = ANY(:doc_ids)")
            params["doc_ids"] = filters["doc_ids"]

        if filters.get("category"):
            clauses.append("chunk_metadata->>'category' = :category")
            params["category"] = filters["category"]
        if filters.get("source_dataset"):
            clauses.append("chunk_metadata->>'source_dataset' = :source_dataset")
            params["source_dataset"] = filters["source_dataset"]
        if filters.get("chunk_type"):
            clauses.append("chunk_type = :chunk_type")
            params["chunk_type"] = filters["chunk_type"]

    return " AND ".join(clauses), params

def row_to_chunk(row: Any, score: float) -> RetrievedChunk:
    """Convert a SQLAlchemy row mapping into a RetrievedChunk dataclass."""
    doc_id = row["ref_doc_id"] if row["corpus"] == "reference" else row["ingested_doc_id"]
    return RetrievedChunk(
        chunk_id=row["chunk_id"],
        doc_id=doc_id or "",
        chunk_type=row["chunk_type"],
        section_title=row["section_title"],
        page_start=row["page_start"],
        page_end=row["page_end"],
        content=row["content"],
        score=round(float(score), 4),
        chunk_metadata=dict(row["chunk_metadata"] or {}),
    )
