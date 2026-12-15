import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import StratifiedGroupKFold

from src.common.config_manager import ConfigManager
from src.common.logger import Logger

log = Logger(__name__)


def build_similarity_groups(texts: list[str], threshold: float = 0.90) -> np.ndarray:
    """Groups documents with a cosine similarity of >= 0.90 under the same group_id."""
    vec = TfidfVectorizer(max_features=5000, stop_words="english")
    tfidf = vec.fit_transform(texts)
    sim_matrix = cosine_similarity(tfidf)
    adjacency = (sim_matrix >= threshold).astype(int)
    _, group_ids = connected_components(adjacency, directed=False)
    return group_ids


def main() -> None:
    config = ConfigManager()
    db_path = Path(config["paths"]["sqlite_db"])
    seed = config["project"]["seed"]

    with sqlite3.connect(db_path) as conn:
        df = pd.read_sql_query("SELECT doc_id, category, clean_text FROM documents", conn)

        # 1. Creation of anti-duplicate groups (near-duplicates with >= 90% similarity)
        groups = build_similarity_groups(df["clean_text"].fillna("").tolist(), threshold=0.90)
        df["group_id"] = groups
        n_groups = len(set(groups))
        log.info(f"Leak-free groups detected : {n_groups} groups for {len(df)} documents.")

        # 2. Spliting into 7 stratified sections by category and sealed by group
        sgkf = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=seed)
        splits = np.empty(len(df), dtype=object)

        for fold_idx, (_, val_idx) in enumerate(sgkf.split(df, df["category"], groups)):
            if fold_idx == 0:
                splits[val_idx] = "test"
            elif fold_idx == 1:
                splits[val_idx] = "val"
            else:
                splits[val_idx] = "train"

        df["split"] = splits

        # 3. UPDATE SQLite table
        updates = list(zip(df["split"], df["doc_id"]))
        conn.executemany("UPDATE documents SET split = ? WHERE doc_id = ?", updates)

    log.info("Spliting StratifiedGroupKFold (train / val / test) saved in SQLite.")

    # 4. Analysis of groups Size
    group_stats = (
        df.groupby("group_id")
        .agg(size=("doc_id", "count"), category=("category", "first"), sample_ids=("doc_id", lambda s: list(s)[:3]))
        .sort_values("size", ascending=False)
    )
    multi_groups = group_stats[group_stats["size"] > 1]
    print(f"\n=== Groups containing more than 1 document : {len(multi_groups)} ===")
    if not multi_groups.empty:
        print(multi_groups.head(15).to_string())

    print("\n=== Final Allocation (category x split) ===")
    print(pd.crosstab(df["category"], df["split"], margins=True))


if __name__ == "__main__":
    main()
