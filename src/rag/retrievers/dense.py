import time
from typing import Any

from sentence_transformers import SentenceTransformer
from sqlalchemy import text

from src.common.config_manager import ConfigManager
from src.common.database import engine
from src.rag.retrievers.base import BaseRetriever, RetrievedChunk, build_where_clause, row_to_chunk

class DenseRetriever(BaseRetriever):
    """1. Pure semantic retrieval using pgvector cosine similarity."""

    name = "1. Dense (pgvector)"

    def __init__(self, config: ConfigManager | None = None, embedder: SentenceTransformer | None = None) -> None:
        self.config = config or ConfigManager()
        model_name = self.config.get("rag", {}).get("embedding_model", "BAAI/bge-small-en-v1.5")
        self.embedder = embedder or SentenceTransformer(model_name)

    def retrieve(
        self, query: str, top_k: int = 5, corpus: str = "reference", filters: dict[str, Any] | None = None
    ) -> tuple[list[RetrievedChunk], float]:
        t0 = time.perf_counter()
        qvec = self.embedder.encode(query, normalize_embeddings=True)
        vec_str = "[" + ",".join(f"{float(x):.6f}" for x in qvec) + "]"

        where_sql, params = build_where_clause(corpus, filters)
        params.update({"v": vec_str, "k": top_k})

        sql = text(f"""
            SELECT chunk_id, corpus, ref_doc_id, ingested_doc_id, chunk_type,
                   section_title, page_start, page_end, content, chunk_metadata,
                   1 - (embedding <=> CAST(:v AS vector)) AS score
            FROM document_chunks
            WHERE {where_sql}
            ORDER BY embedding <=> CAST(:v AS vector)
            LIMIT :k;
        """)

        with engine.connect() as conn:
            rows = conn.execute(sql, params).mappings().all()

        return [row_to_chunk(r, r["score"]) for r in rows], (time.perf_counter() - t0) * 1000
