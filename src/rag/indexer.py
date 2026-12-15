import json
from typing import Any

from sentence_transformers import SentenceTransformer
from sqlalchemy import text

from src.common.config_manager import ConfigManager
from src.common.database import engine, init_db
from src.common.logger import Logger
from src.rag.chunker import DocumentChunker

log = Logger(__name__)

class VectorIndexer:
    """Chunks documents from Neon, computes BGE-small embeddings, and atomically upserts into `document_chunks`."""
    def __init__(self, config: ConfigManager | None = None) -> None:
        init_db()
        self.config = config or ConfigManager()
        rag_cfg = self.config.get("rag", {})

        self.chunker = DocumentChunker(self.config)
        self.model_name = self.chunker.embedding_model
        self.batch_size = int(rag_cfg.get("batch_size", 32))             # 32
        self.min_chunk_tokens = int(rag_cfg.get("min_chunk_tokens", 20)) # 20
        self.embedder = SentenceTransformer(self.model_name)

    def index_corpus(self, corpus: str = "reference", doc_ids: list[str] | None = None) -> int:
        """Chunk and embed documents from `reference_documents` or `ingested_documents` atomically."""
        if corpus not in {"reference", "production"}:
            raise ValueError(f"Invalid corpus: {corpus}")

        source_table = "reference_documents" if corpus == "reference" else "ingested_documents"
        fk_col = "ref_doc_id" if corpus == "reference" else "ingested_doc_id"

        query = f"SELECT * FROM {source_table}"
        params: dict[str, Any] = {}
        if doc_ids:
            query += " WHERE doc_id = ANY(CAST(:doc_ids AS text[]))"
            params["doc_ids"] = doc_ids
        query += " ORDER BY doc_id;"

        with engine.connect() as conn:
            rows = [dict(r) for r in conn.execute(text(query), params).mappings().all()]

        log.info(f"Loaded {len(rows)} document(s) from `{source_table}` for indexing (corpus={corpus}).")

        all_chunks: list[dict[str, Any]] = []
        dropped_short = 0

        for row in rows:
            raw_chunks = self.chunker.chunk_document(row, corpus=corpus)
            # Filter out tiny noise chunks (< min_chunk_tokens) and re-index sequentially
            valid_chunks = [c for c in raw_chunks if c["chunk_token_count"] >= self.min_chunk_tokens]
            dropped_short += len(raw_chunks) - len(valid_chunks)

            for seq_idx, c in enumerate(valid_chunks):
                c["chunk_index"] = seq_idx
                c["corpus"] = corpus
                c["ref_doc_id"] = row["doc_id"] if corpus == "reference" else None
                c["ingested_doc_id"] = row["doc_id"] if corpus == "production" else None
            all_chunks.extend(valid_chunks)

        if dropped_short:
            log.info(f"Filtered out {dropped_short} micro-chunk(s) with < {self.min_chunk_tokens} tokens.")

        if not all_chunks:
            log.warning("No valid chunks produced.")
            return 0

        log.info(f"Computing embeddings for {len(all_chunks)} chunks with {self.model_name}...")
        vectors = self.embedder.encode(
            [c["content"] for c in all_chunks],
            batch_size=self.batch_size,
            normalize_embeddings=True,
            show_progress_bar=True,
        )

        insert_sql = text("""
            INSERT INTO document_chunks (
                chunk_id, corpus, ref_doc_id, ingested_doc_id, chunk_index,
                chunk_type, section_title, page_start, page_end,
                chunk_token_count, content, chunk_metadata, embedding, embedding_model
            )
            VALUES (
                :chunk_id, :corpus, :ref_doc_id, :ingested_doc_id, :chunk_index,
                :chunk_type, :section_title, :page_start, :page_end,
                :chunk_token_count, :content, CAST(:chunk_metadata AS jsonb),
                CAST(:embedding AS vector), :embedding_model
            );
        """)

        target_ids = [r["doc_id"] for r in rows]
        step = 100

        # Single atomic transaction: DELETE old chunks + batch INSERT new chunks + UPDATE status
        with engine.begin() as conn:
            conn.execute(
                text(f"DELETE FROM document_chunks WHERE corpus = :corpus AND {fk_col} = ANY(CAST(:ids AS text[]));"),
                {"corpus": corpus, "ids": target_ids},
            )

            for i in range(0, len(all_chunks), step):
                batch_payload = []
                for chunk, vec in zip(all_chunks[i : i + step], vectors[i : i + step]):
                    vec_str = "[" + ",".join(f"{float(x):.6f}" for x in vec) + "]"
                    batch_payload.append(
                        {
                            "chunk_id": chunk["chunk_id"],
                            "corpus": chunk["corpus"],
                            "ref_doc_id": chunk["ref_doc_id"],
                            "ingested_doc_id": chunk["ingested_doc_id"],
                            "chunk_index": chunk["chunk_index"],
                            "chunk_type": chunk["chunk_type"],
                            "section_title": chunk["section_title"],
                            "page_start": chunk["page_start"],
                            "page_end": chunk["page_end"],
                            "chunk_token_count": chunk["chunk_token_count"],
                            "content": chunk["content"],
                            "chunk_metadata": json.dumps(chunk["chunk_metadata"], ensure_ascii=False),
                            "embedding": vec_str,
                            "embedding_model": chunk["embedding_model"],
                        }
                    )
                conn.execute(insert_sql, batch_payload)

            if corpus == "production" and target_ids:
                conn.execute(
                    text(
                        "UPDATE ingested_documents SET status = 'indexed', updated_at = NOW() "
                        "WHERE doc_id = ANY(CAST(:ids AS text[]));"
                    ),
                    {"ids": target_ids},
                )

        log.info(f"Atomically indexed {len(all_chunks)} chunks across {len(target_ids)} docs (corpus={corpus}).")
        return len(all_chunks)

if __name__ == "__main__":
    total = VectorIndexer().index_corpus(corpus="reference")
    print(f"\nOK — {total} reference chunks indexed on Neon.")
