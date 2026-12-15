import json
from pathlib import Path

EVAL_PATH = Path("data/eval/eval_dataset.json")

# query_type:
#   - factual_lookup : Single precise fact (e.g., "What was the revenue in 2023?")
#   - narrative      : Prose comprehension (e.g., "How does the Overlay Utility handle duplicates?")
#   - aggregation    : Sum, average, count (e.g., "What is the total of all taxes?")
#   - comparison     : Comparison across entities (e.g., "Which year had higher revenue?")
#   - negative       : No answer in corpus (e.g., "What is the CEO's salary?") -> is_negative=True
#
# is_negative:
#   - True  : Out-of-corpus negative query (kept in eval to verify low retrieval scores)
#   - False : Answer exists in corpus (items with query == "" are unannotated and excluded)
#
# expected_category: financial | administrative | operational | knowledge_reference
# expected_format  : pdf | xlsx | email | png | json
#
# verification_method:
#   - full_text : Gold chunks verified via full-text search in the database
#   - metadata  : Gold document identified via structured metadata (email headers, receipt fields, file name)
#   - manual    : Gold chunks verified by reading the document directly


def create_eval_dataset(n_items: int = 40) -> Path:
    """Create data/eval/eval_dataset.json as a flat list of 40 evaluation entries."""
    EVAL_PATH.parent.mkdir(parents=True, exist_ok=True)
    if EVAL_PATH.exists():
        raise FileExistsError(f"{EVAL_PATH} already exists — refusing to overwrite existing annotations.")

    items = [
        {
            "eval_id": f"eval_{i:03d}",
            "query": "",
            "query_type": "factual_lookup",
            "is_negative": False,
            "ground_truth_answer": "",
            "gold_chunk_ids": [],
            "gold_doc_ids": [],
            "expected_category": "",
            "expected_format": "",
            "verification_method": "",
            "notes": "",
        }
        for i in range(1, n_items + 1)
    ]

    EVAL_PATH.write_text(json.dumps(items, indent=2, ensure_ascii=False), encoding="utf-8")
    return EVAL_PATH


if __name__ == "__main__":
    out = create_eval_dataset(n_items=40)
    print(f"OK -> Created {out} with 40 evaluation entries.")
