import time
from typing import Any

from src.common.config_manager import ConfigManager
from src.rag.retrievers.base import BaseRetriever, RetrievedChunk
from src.rag.retrievers.dense import DenseRetriever
from src.rag.retrievers.lexical import BM25Retriever

class HybridRRFRetriever(BaseRetriever):
    """3. Hybrid retrieval fusing Dense (pgvector) + Lexical (tsvector) via Reciprocal Rank Fusion."""

    name = "3. Hybrid (Dense + Lexical RRF)"

    def __init__(
        self,
        dense: DenseRetriever,
        lexical: BM25Retriever,
        config: ConfigManager | None = None,
    ) -> None:
        self.config = config or ConfigManager()
        rag_cfg = self.config.get("rag", {})
        self.dense = dense
        self.lexical = lexical
        self.rrf_k = int(rag_cfg.get("rrf_k", 60))               # 60
        self.candidate_k = int(rag_cfg.get("candidate_k", 30))   # 30

    def retrieve(
        self, query: str, top_k: int = 5, corpus: str = "reference", filters: dict[str, Any] | None = None
    ) -> tuple[list[RetrievedChunk], float]:
        t0 = time.perf_counter()
        dense_hits, _ = self.dense.retrieve(query, top_k=self.candidate_k, corpus=corpus, filters=filters)
        lex_hits, _ = self.lexical.retrieve(query, top_k=self.candidate_k, corpus=corpus, filters=filters)

        rrf_scores: dict[str, float] = {}
        chunk_map: dict[str, RetrievedChunk] = {}

        for rank, item in enumerate(dense_hits, start=1):
            rrf_scores[item.chunk_id] = rrf_scores.get(item.chunk_id, 0.0) + 1.0 / (self.rrf_k + rank)
            chunk_map[item.chunk_id] = item

        for rank, item in enumerate(lex_hits, start=1):
            rrf_scores[item.chunk_id] = rrf_scores.get(item.chunk_id, 0.0) + 1.0 / (self.rrf_k + rank)
            chunk_map.setdefault(item.chunk_id, item)

        ranked_ids = sorted(rrf_scores, key=lambda cid: rrf_scores[cid], reverse=True)[:top_k]
        results: list[RetrievedChunk] = []
        for cid in ranked_ids:
            c = chunk_map[cid]
            c.score = round(rrf_scores[cid], 4)
            results.append(c)

        return results, (time.perf_counter() - t0) * 1000
