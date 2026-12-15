import time
from typing import Any

from sentence_transformers import CrossEncoder

from src.common.config_manager import ConfigManager
from src.rag.retrievers.base import BaseRetriever, RetrievedChunk
from src.rag.retrievers.hybrid import HybridRRFRetriever

class HybridRerankRetriever(BaseRetriever):
    """4. Two-stage retrieval: Hybrid RRF candidates reranked by a Cross-Encoder model."""

    name = "4. Hybrid RRF + Cross-Encoder Reranker"

    def __init__(self, hybrid: HybridRRFRetriever, config: ConfigManager | None = None) -> None:
        self.config = config or ConfigManager()
        rag_cfg = self.config.get("rag", {})
        self.hybrid = hybrid
        self.candidate_k = int(rag_cfg.get("candidate_k", 30))  # 30
        model_name = rag_cfg.get("reranker_model", "BAAI/bge-reranker-base")
        self.reranker = CrossEncoder(model_name)

    def retrieve(
        self, query: str, top_k: int = 5, corpus: str = "reference", filters: dict[str, Any] | None = None
    ) -> tuple[list[RetrievedChunk], float]:
        t0 = time.perf_counter()
        candidates, _ = self.hybrid.retrieve(query, top_k=self.candidate_k, corpus=corpus, filters=filters)
        if not candidates:
            return [], (time.perf_counter() - t0) * 1000

        pairs = [(query, c.content) for c in candidates]
        ce_scores = self.reranker.predict(pairs)

        for chunk, score in zip(candidates, ce_scores):
            chunk.score = round(float(score), 4)

        reranked = sorted(candidates, key=lambda c: c.score, reverse=True)[:top_k]
        return reranked, (time.perf_counter() - t0) * 1000
