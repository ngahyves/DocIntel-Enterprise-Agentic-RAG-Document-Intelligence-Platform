import json
from pathlib import Path
from typing import Any

from sqlalchemy import text

from src.common.config_manager import ConfigManager
from src.common.database import engine, init_db
from src.common.logger import Logger
from src.parsing.router import DocumentRouter
from src.preprocessing.text_normalizer import TextNormalizer

log = Logger(__name__)

class DocumentIngestor:
    """Ingests a raw file: routes to the right parser, normalizes text, and saves to Neon."""

    def __init__(self, config: ConfigManager | None = None) -> None:
        """Initialize the router, normalizer, and ensure `ingested_documents` exists."""
        self.config = config or ConfigManager()
        self.router = DocumentRouter(self.config)
        self.normalizer = TextNormalizer()
        init_db()

    def ingest_file(self, file_path: str | Path) -> list[dict[str, Any]]:
        """Parse a raw file, normalize its text, and insert/update it in `ingested_documents`."""
        path = Path(file_path)
        parsed_docs = self.router.route_file(path)
        if not parsed_docs:
            raise ValueError(f"No readable document extracted from {path.name}")

        saved: list[dict[str, Any]] = []
        sql = text("""
            INSERT INTO ingested_documents (
                doc_id, source_dataset, sub_category, file_name, file_format,
                parse_method, file_path, raw_text, clean_text, doc_metadata, sections, status
            )
            VALUES (
                :doc_id, :source_dataset, :sub_category, :file_name, :file_format,
                :parse_method, :file_path, :raw_text, :clean_text,
                CAST(:doc_metadata AS jsonb), CAST(:sections AS jsonb), 'parsed'
            )
            ON CONFLICT (doc_id) DO UPDATE SET
                source_dataset = EXCLUDED.source_dataset,
                sub_category   = EXCLUDED.sub_category,
                file_name      = EXCLUDED.file_name,
                file_format    = EXCLUDED.file_format,
                parse_method   = EXCLUDED.parse_method,
                file_path      = EXCLUDED.file_path,
                raw_text       = EXCLUDED.raw_text,
                clean_text     = EXCLUDED.clean_text,
                doc_metadata   = EXCLUDED.doc_metadata,
                sections       = EXCLUDED.sections,
                category       = NULL,
                confidence     = NULL,
                auto_route     = NULL,
                status         = 'parsed',
                updated_at     = NOW();
        """)

        with engine.begin() as conn:
            for doc in parsed_docs:
                clean_text = self.normalizer.normalize(doc.text)
                if not clean_text:
                    continue

                conn.execute(
                    sql,
                    {
                        "doc_id": doc.doc_id,
                        "source_dataset": doc.source_dataset,
                        "sub_category": doc.category if doc.category != "unknown" else doc.file_format,
                        "file_name": path.name,
                        "file_format": doc.file_format,
                        "parse_method": doc.parse_method,
                        "file_path": doc.file_path,
                        "raw_text": doc.text,
                        "clean_text": clean_text,
                        "doc_metadata": json.dumps(doc.metadata, ensure_ascii=False),
                        "sections": json.dumps(doc.sections, ensure_ascii=False),
                    },
                )
                saved.append(
                    {
                        "doc_id": doc.doc_id,
                        "file_name": path.name,
                        "file_format": doc.file_format,
                        "parse_method": doc.parse_method,
                        "char_count": len(clean_text),
                        "doc_metadata": doc.metadata,
                        "status": "parsed",
                    }
                )

        log.info(f"Ingested {len(saved)} document(s) from {path.name} into Neon.")
        return saved
