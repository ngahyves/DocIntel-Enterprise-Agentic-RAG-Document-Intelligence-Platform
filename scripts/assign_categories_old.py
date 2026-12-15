
import re
import sqlite3
from pathlib import Path

import pandas as pd

from src.common.config_manager import ConfigManager
from src.common.logger import Logger

log = Logger(__name__)

SEMANTIC_PROFILES: dict[str, set[str]] = {
    "financial": {
        "invoice", "receipt", "subtotal", "total", "tax", "payment", "cash",
        "change", "price", "pricing", "cost", "budget", "revenue", "profit",
        "loss", "equity", "balance", "asset", "liability", "accounting",
        "billing", "expense", "treasury", "yield", "fred", "gdp", "inflation",
        "stock", "dividend", "currency", "exchange", "dollar", "sales", "fee",
    },
    "administrative": {
        "form", "signature", "sign", "signed", "applicant", "approved",
        "department", "division", "section", "article", "regulation", "statute",
        "law", "act", "pursuant", "shall", "compliance", "policy", "contract",
        "agreement", "license", "registration", "official", "government",
        "ministry", "authority", "certificate", "confidential", "notice",
        "clause", "jurisdiction", "address", "phone", "fax", "submitted",
        "application", "supervisor", "record", "office",
    },
    "operational": {
        "meeting", "schedule", "project", "team", "attached", "update",
        "status", "manual", "instruction", "step", "warning", "caution",
        "install", "operation", "maintenance", "device", "button", "power",
        "user", "guide", "procedure", "task", "support", "agenda", "workflow",
        "action", "issue", "review", "plan", "deliverable", "milestone",
    },
    "knowledge_reference": {
        "abstract", "introduction", "method", "results", "conclusion",
        "references", "figure", "experiment", "analysis", "species", "born",
        "founded", "population", "located", "album", "championship", "history",
        "taxonomy", "university", "journal", "issn", "isbn", "coordinates",
        "edition", "artist", "genre", "publisher", "county", "country",
        "study", "research", "paper", "author", "authors", "published",
        "sample", "properties", "classification", "series", "observation",
    },
}

def classify_by_semantic_profiles(raw_text: str) -> tuple[str, bool]:
    """classify documents and Fallback to "operational" if no signal is present."""
    tokens = set(re.findall(r"[a-z]+", raw_text.lower()))

    scores: dict[str, int] = {
        "operational": 0,
        "financial": 0,
        "administrative": 0,
        "knowledge_reference": 0,
    }
    for label, vocab in SEMANTIC_PROFILES.items():
        score = len(tokens.intersection(vocab))
        if label == "financial" and any(sym in raw_text for sym in ("$", "¥", "€")):
            score += 1
        scores[label] = score

    best_score = max(scores.values())
    if best_score == 0:
        return "operational", True

    best_label = max(scores, key=lambda k: scores[k])
    return best_label, False



def main() -> None:
    config = ConfigManager()
    db_path = Path(config["paths"]["sqlite_db"])

    with sqlite3.connect(db_path) as conn:
        rows = conn.execute("SELECT doc_id, text FROM documents").fetchall()
        results = [(doc_id, *classify_by_semantic_profiles(str(text or ""))) for doc_id, text in rows]

        updates = [(cat, doc_id) for doc_id, cat, _ in results]
        fallback_count = sum(1 for _, _, is_fb in results if is_fb)

        conn.executemany("UPDATE documents SET category = ? WHERE doc_id = ?", updates)
        df = pd.read_sql_query("SELECT sub_category, category FROM documents", conn)

    log.info(f"Semantic classification complete (fallbacks used : {fallback_count}/{len(results)}).")
    print("\n=== sub_category Matrix-> category (Pure Semantic Profiles) ===")
    print(pd.crosstab(df["sub_category"], df["category"], margins=True))

if __name__ == "__main__":
    main()