import sqlite3
from pathlib import Path

import pandas as pd

from src.common.config_manager import ConfigManager
from src.common.logger import Logger
from src.preprocessing.text_normalizer import TextNormalizer

log = Logger(__name__)


def main() -> None:
    config = ConfigManager()
    db_path = Path(config["paths"]["sqlite_db"])
    normalizer = TextNormalizer()

    with sqlite3.connect(db_path) as conn:
        rows = conn.execute("SELECT doc_id, text FROM documents").fetchall()
        updates = [(normalizer.normalize(str(text or "")), doc_id) for doc_id, text in rows]
        conn.executemany("UPDATE documents SET clean_text = ? WHERE doc_id = ?", updates)

        df = pd.read_sql_query("SELECT doc_id, category, clean_text FROM documents", conn)

    log.info(f"Column 'clean_text' updated in {db_path} ({len(df)} documents).")

    for cat in ("financial", "administrative", "operational", "knowledge_reference"):
        sample = next(df[df["category"] == cat].itertuples())
        print(f"\n=== Aperçu clean_text ({cat} | {sample.doc_id}) ===")
        print(sample.clean_text[:300])


if __name__ == "__main__":
    main()
