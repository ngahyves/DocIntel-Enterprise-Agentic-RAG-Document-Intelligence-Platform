from pathlib import Path
from typing import Any

from sqlalchemy import text

from src.common.database import engine, init_db
from src.common.logger import Logger
from src.inference.classifier import DocumentClassifierONNX

log = Logger(__name__)

class DocumentClassificationService:
    """Applies the ONNX classifier to any document stored in Neon (`ingested_documents`)."""

    def __init__(self, model_dir: str | Path | None = None) -> None:
        """Initialize the ONNX classifier and ensure the Neon table exists."""
        init_db()
        self.classifier = DocumentClassifierONNX(model_dir=model_dir)

    def classify_documents(self, doc_ids: list[str]) -> list[dict[str, Any]]:
        """Classify (or reclassify) the given doc_ids in Neon regardless of their current status."""
        if not doc_ids:
            return []

        results: list[dict[str, Any]] = []
        select_sql = text("SELECT doc_id, clean_text FROM ingested_documents WHERE doc_id = :doc_id;")
        update_sql = text("""
            UPDATE ingested_documents
            SET category   = :category,
                confidence = :confidence,
                auto_route = :auto_route,
                status     = :status,
                updated_at = NOW()
            WHERE doc_id = :doc_id;
        """)

        with engine.begin() as conn:
            for doc_id in doc_ids:
                row = conn.execute(select_sql, {"doc_id": doc_id}).first()
                if row is None:
                    log.warning(f"Document not found in `ingested_documents`: {doc_id}")
                    continue

                pred = self.classifier.predict(row.clean_text, is_normalized=True)
                new_status = "classified" if pred["auto_route"] else "requires_review"

                conn.execute(
                    update_sql,
                    {
                        "doc_id": doc_id,
                        "category": pred["category"],
                        "confidence": pred["confidence"],
                        "auto_route": pred["auto_route"],
                        "status": new_status,
                    },
                )
                results.append({"doc_id": doc_id, **pred, "status": new_status})
                log.info(
                    f"Classified {doc_id} -> {pred['category']} "
                    f"(conf={pred['confidence']:.2%}, status={new_status})"
                )

        return results

    def classify_unclassified(self) -> list[dict[str, Any]]:
        """Classify all documents in `ingested_documents` where category IS NULL."""
        with engine.connect() as conn:
            ids = [
                r[0]
                for r in conn.execute(
                    text("SELECT doc_id FROM ingested_documents WHERE category IS NULL;")
                ).all()
            ]
        return self.classify_documents(ids)

    def classify_all(self) -> list[dict[str, Any]]:
        """Classify or reclassify every document currently stored in `ingested_documents`."""
        with engine.connect() as conn:
            ids = [r[0] for r in conn.execute(text("SELECT doc_id FROM ingested_documents;")).all()]
        return self.classify_documents(ids)

