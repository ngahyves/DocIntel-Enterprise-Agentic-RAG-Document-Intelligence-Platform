import re
import time
from typing import Any

from rank_bm25 import BM25Okapi
from sqlalchemy import text

from src.common.database import engine
from src.rag.retrievers.base import BaseRetriever, RetrievedChunk, row_to_chunk

def _tokenize(text_str: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text_str.lower())

class BM25Retriever(BaseRetriever):
    """2. True lexical BM25 retrieval (Okapi BM25 with IDF weighting)."""

    name = "2. Lexical (BM25Okapi)"

    def __init__(self) -> None:
        self._cache: dict[str, tuple[list[RetrievedChunk], BM25Okapi]] = {}

    def _load_corpus(self, corpus: str) -> tuple[list[RetrievedChunk], BM25Okapi]:
        if corpus not in self._cache:
            sql = text("""
                SELECT chunk_id, corpus, ref_doc_id, ingested_doc_id, chunk_type,
                       section_title, page_start, page_end, content, chunk_metadata
                FROM document_chunks
                WHERE corpus = :corpus AND chunk_type != 'table_global'
                ORDER BY chunk_id;
            """)
            with engine.connect() as conn:
                rows = conn.execute(sql, {"corpus": corpus}).mappings().all()

            chunks = [row_to_chunk(r, 0.0) for r in rows]
            tokenized = [_tokenize(c.content) for c in chunks]
            self._cache[corpus] = (chunks, BM25Okapi(tokenized))
        return self._cache[corpus]

    def retrieve(
        self, query: str, top_k: int = 5, corpus: str = "reference", filters: dict[str, Any] | None = None
    ) -> tuple[list[RetrievedChunk], float]:
        t0 = time.perf_counter()
        chunks, bm25 = self._load_corpus(corpus)
        q_tokens = _tokenize(query)
        if not q_tokens or not chunks:
            return [], 0.0

        scores = bm25.get_scores(q_tokens)
        ranked_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)

        results: list[RetrievedChunk] = []
        for idx in ranked_indices:
            sc = float(scores[idx])
            if sc <= 0.0:
                break
            c = chunks[idx]
            if filters and any(filters.get(k) and c.chunk_metadata.get(k) != filters[k] for k in ("category", "file_format", "source_dataset")):
                continue
            results.append(
                RetrievedChunk(
                    chunk_id=c.chunk_id,
                    doc_id=c.doc_id,
                    chunk_type=c.chunk_type,
                    section_title=c.section_title,
                    page_start=c.page_start,
                    page_end=c.page_end,
                    content=c.content,
                    score=round(sc, 4),
                    chunk_metadata=c.chunk_metadata,
                )
            )
            if len(results) >= top_k:
                break

        return results, (time.perf_counter() - t0) * 1000
