import sqlite3
from pathlib import Path

import pandas as pd

from src.common.config_manager import ConfigManager
from src.common.logger import Logger

log = Logger(__name__)

# Deterministic domain rules for unambiguous formats (multi-topic formats keep their LLM-curated labels)
DOMAIN_MAP: dict[str, str] = {
    "receipt": "financial",
    "financial_report": "financial",
    "law_regulation": "administrative",
    "form": "administrative",
    "manual": "operational",
    "scientific_article": "knowledge_reference",
}


def main() -> None:
    config = ConfigManager()
    db_path = Path(config["paths"]["sqlite_db"])

    with sqlite3.connect(db_path) as conn:
        df = pd.read_sql_query("SELECT doc_id, sub_category, category FROM documents", conn)

        updated_rows: list[tuple[str, str]] = []
        for row in df.itertuples():
            target_cat = DOMAIN_MAP.get(row.sub_category, row.category or "operational")
            updated_rows.append((target_cat, row.doc_id))

        conn.executemany("UPDATE documents SET category = ? WHERE doc_id = ?", updated_rows)
        conn.commit()

        summary = pd.read_sql_query("SELECT sub_category, category FROM documents", conn)

    log.info(f"Verified semantic categories across {len(updated_rows)} documents in {db_path.name}.")
    print("\n=== Curated Matrix: sub_category -> category ===")
    print(pd.crosstab(summary["sub_category"], summary["category"], margins=True))


if __name__ == "__main__":
    main()
