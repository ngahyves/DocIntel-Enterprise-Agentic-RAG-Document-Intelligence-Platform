import sqlite3
from pathlib import Path

from sqlalchemy import text

from src.common.config_manager import ConfigManager
from src.common.database import engine, init_db
from src.common.logger import Logger

log = Logger(__name__)

def seed_reference_corpus(sqlite_path: str | Path | None = None) -> None:
    """Copy the 812 curated documents from SQLite into Neon `reference_documents`."""
    config = ConfigManager()
    db_path = Path(sqlite_path or config["paths"]["sqlite_db"])
    if not db_path.exists():
        raise FileNotFoundError(f"Reference SQLite database not found: {db_path}")

    init_db()

    with sqlite3.connect(db_path) as sconn:
        sconn.row_factory = sqlite3.Row
        rows = sconn.execute("""
            SELECT doc_id, source, sub_category, file_format, parse_method,
                   file_path, text, clean_text, metadata_json, sections_json,
                   category, split
            FROM documents
            ORDER BY doc_id;
        """).fetchall()

    log.info(f"Loaded {len(rows)} reference documents from {db_path}.")

    upsert_sql = text("""
        INSERT INTO reference_documents (
            doc_id, source_dataset, sub_category, file_format, parse_method,
            file_path, raw_text, clean_text, doc_metadata, sections, category, split
        )
        VALUES (
            :doc_id, :source_dataset, :sub_category, :file_format, :parse_method,
            :file_path, :raw_text, :clean_text,
            CAST(:doc_metadata AS jsonb), CAST(:sections AS jsonb), :category, :split
        )
        ON CONFLICT (doc_id) DO UPDATE SET
            source_dataset = EXCLUDED.source_dataset,
            sub_category   = EXCLUDED.sub_category,
            file_format    = EXCLUDED.file_format,
            parse_method   = EXCLUDED.parse_method,
            file_path      = EXCLUDED.file_path,
            raw_text       = EXCLUDED.raw_text,
            clean_text     = EXCLUDED.clean_text,
            doc_metadata   = EXCLUDED.doc_metadata,
            sections       = EXCLUDED.sections,
            category       = EXCLUDED.category,
            split          = EXCLUDED.split;
    """)
    #list of 812 Python dictionaries, each corresponding to a line to be inserted into 
    # "reference_documents" (with the keys: ":doc_id", ":source_dataset", ":raw_text")
    payload = [
        {
            "doc_id": r["doc_id"],
            "source_dataset": r["source"],
            "sub_category": r["sub_category"],
            "file_format": r["file_format"],
            "parse_method": r["parse_method"],
            "file_path": r["file_path"],
            "raw_text": (r["text"] or "").replace("\x00", ""),
            "clean_text": (r["clean_text"] or "").replace("\x00", ""),
            "doc_metadata": (r["metadata_json"] or "{}").replace("\\u0000", "").replace("\x00", ""), #if empty
            "sections": (r["sections_json"] or "[]").replace("\\u0000", "").replace("\x00", ""), # if empty
            "category": r["category"],
            "split": r["split"],
        }
        for r in rows
    ]

    # batch ingestion to avoid SSL serverless Neon errors
    batch_size = 50
    for i in range(0, len(payload), batch_size):
        batch = payload[i : i + batch_size]
        with engine.begin() as pconn:
            pconn.execute(upsert_sql, batch)
        log.info(f"Seeded {min(i + batch_size, len(payload))}/{len(payload)} reference documents...")


    with engine.connect() as pconn:
        total = pconn.execute(text("SELECT COUNT(*) FROM reference_documents;")).scalar()
        by_cat = pconn.execute(text(
            "SELECT category, COUNT(*) FROM reference_documents GROUP BY category ORDER BY COUNT(*) DESC;"
        )).all()
        by_split = pconn.execute(text(
            "SELECT split, COUNT(*) FROM reference_documents GROUP BY split ORDER BY split;"
        )).all()

    print(f"\n=== Neon `reference_documents` seeded: {total} rows ===")
    print("By category:", dict(by_cat))
    print("By split   :", dict(by_split))

if __name__ == "__main__":
    seed_reference_corpus()
