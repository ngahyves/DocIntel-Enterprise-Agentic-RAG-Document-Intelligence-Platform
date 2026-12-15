import json
import shutil
import sqlite3
from pathlib import Path

import pandas as pd

from src.common.config_manager import ConfigManager
from src.common.logger import Logger
from src.parsing.router import DocumentRouter

log = Logger(__name__)

def main() -> None:
    """Build the SQLite dataset from DocumentRouter while preserving curated labels, clean_text, and splits."""
    config = ConfigManager()
    db_path = Path(config["paths"]["sqlite_db"])
    db_path.parent.mkdir(parents=True, exist_ok=True)

    # 1. Create an automatic safety backup and snapshot existing curated columns
    saved_cols: dict[str, tuple[str, str | None, str | None, str | None]] = {}
    if db_path.exists():
        backup_path = db_path.with_name(f"{db_path.stem}_backup.db")
        shutil.copy2(db_path, backup_path)
        log.info(f"Safety backup created at {backup_path}")

        with sqlite3.connect(db_path) as conn:
            cols = {r[1] for r in conn.execute("PRAGMA table_info(documents)").fetchall()}
            if {"doc_id", "category"}.issubset(cols):
                sub_expr = "sub_category" if "sub_category" in cols else "NULL"
                split_expr = "split" if "split" in cols else "NULL"
                clean_expr = "clean_text" if "clean_text" in cols else "NULL"
                rows_prev = conn.execute(
                    f"SELECT doc_id, category, {sub_expr}, {split_expr}, {clean_expr} FROM documents"
                ).fetchall()
                saved_cols = {r[0]: (r[1], r[2], r[3], r[4]) for r in rows_prev}
                log.info(f"Preserved curated metadata/labels for {len(saved_cols)} existing documents.")

    # 2. Run DocumentRouter on all sources (extracts text, metadata, and page/sheet sections)
    docs = DocumentRouter(config).parse_all()

    rows = []
    for d in docs:
        if saved_cols and d.doc_id not in saved_cols:
            continue
        prev = saved_cols.get(d.doc_id)
        rows.append(
            {
                "doc_id": d.doc_id,
                "source": d.source_dataset,
                "file_format": d.file_format,
                "category": prev[0] if prev else d.category,
                "text": d.text,
                "parse_method": d.parse_method,
                "file_path": d.file_path,
                "sub_category": prev[1] if prev else d.category,
                "split": prev[2] if prev else None,
                "clean_text": prev[3] if prev else None,
                "metadata_json": json.dumps(d.metadata, ensure_ascii=False),
                "sections_json": json.dumps(d.sections, ensure_ascii=False),
            }
        )

    df = pd.DataFrame(rows)
    before = len(df)
    df = df.drop_duplicates(subset=["doc_id"]).reset_index(drop=True)
    log.info(f"Deduplication : {before} -> {len(df)} unique documents.")

    # 3. Save complete table in SQLite
    with sqlite3.connect(db_path) as conn:
        conn.execute("DROP TABLE IF EXISTS documents;")
        conn.execute(
            """
            CREATE TABLE documents (
                doc_id        TEXT PRIMARY KEY,
                source        TEXT NOT NULL,
                file_format   TEXT NOT NULL,
                category      TEXT NOT NULL,
                text          TEXT NOT NULL,
                parse_method  TEXT NOT NULL,
                file_path     TEXT,
                sub_category  TEXT,
                split         TEXT,
                clean_text    TEXT,
                metadata_json TEXT NOT NULL DEFAULT '{}',
                sections_json TEXT NOT NULL DEFAULT '[]'
            );
            """
        )
        df.to_sql("documents", conn, if_exists="append", index=False)
        conn.execute("CREATE INDEX idx_documents_category ON documents(category);")
        conn.execute("CREATE INDEX idx_documents_split ON documents(split);")

    log.info(f"Base SQLite saved : {db_path}")
    print("\n=== Documents saved by Category ===")
    print(df["category"].value_counts())
    print("\n=== Documents saved by Split ===")
    print(df["split"].value_counts(dropna=False))

if __name__ == "__main__":
    main()

