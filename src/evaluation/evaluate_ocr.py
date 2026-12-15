import json
import re
import sqlite3
from collections import Counter
from pathlib import Path

import jiwer
import pandas as pd
import pyarrow.parquet as pq

from src.common.config_manager import ConfigManager
from src.common.logger import Logger

log = Logger(__name__)


def _clean(text: str) -> str:
    """Casse et espaces normalisés : compare le contenu, pas la mise en forme."""
    return re.sub(r"\s+", " ", text.lower()).strip()


def _word_scores(ref: str, hyp: str) -> dict:
    """Recall / precision / F1 sur les mots (multiset), insensible à l'ordre."""
    ref_c, hyp_c = Counter(ref.split()), Counter(hyp.split())
    common = sum((ref_c & hyp_c).values())
    recall = common / sum(ref_c.values()) if ref_c else 0.0
    precision = common / sum(hyp_c.values()) if hyp_c else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {"recall": recall, "precision": precision, "f1": f1}


def _load_funsd_gt(ann_dir: Path) -> dict[str, str]:
    """GT FUNSD = concaténation des items annotés (form[])."""
    gt = {}
    for p in sorted(ann_dir.glob("*.json")):
        data = json.loads(p.read_text(encoding="utf-8", errors="ignore"))
        words = [it.get("text", "").strip() for it in data.get("form", []) if it.get("text", "").strip()]
        gt[f"funsd_{p.stem}"] = " ".join(words)
    return gt


def _load_cord_gt(parquet_path: Path) -> dict[str, str]:
    """GT CORD = mots des valid_line[] (ligne à ligne), sans charger les images."""
    gt = {}
    pf = pq.ParquetFile(parquet_path)
    idx = 0
    for batch in pf.iter_batches(batch_size=50, columns=["ground_truth"]):
        for gt_raw in batch.column("ground_truth").to_pylist():
            data = json.loads(gt_raw)
            words = [
                str(w.get("text", "")).strip()
                for line in data.get("valid_line", [])
                for w in line.get("words", [])
                if str(w.get("text", "")).strip()
            ]
            gt[f"cord_{idx:03d}"] = " ".join(words)
            idx += 1
    return gt


def evaluate(df_sub: pd.DataFrame, gt_map: dict[str, str], label: str) -> dict:
    rows = []
    for row in df_sub.itertuples():
        ref = _clean(gt_map.get(row.doc_id, ""))
        hyp = _clean(str(row.text or ""))
        if not ref:
            continue
        scores = _word_scores(ref, hyp)
        # CER/WER gardés en secondaire (comparable à la littérature)
        rows.append({
            "doc_id": row.doc_id,
            **scores,
            "cer": jiwer.cer(ref, hyp),
            "wer": jiwer.wer(ref, hyp),
            "len_gt": len(ref),
            "len_ocr": len(hyp),
        })

    df = pd.DataFrame(rows)

    print(f"\n=== {label} ({len(df)} documents) ===")
    print(f"Recall    : {df['recall'].mean():.3f}")
    print(f"Precision : {df['precision'].mean():.3f}")
    print(f"F1        : {df['f1'].mean():.3f}")
    print(f"(secondaire) CER : {df['cer'].mean():.3f} | WER : {df['wer'].mean():.3f}")
    print(f"Ratio longueur OCR/GT : {(df['len_ocr'] / df['len_gt']).mean():.2f}x")

    print("\nTop 3 pires (F1) :")
    print(df.sort_values("f1").head(3)[["doc_id", "f1", "recall", "precision", "cer"]].to_string(index=False))

    return {
        "dataset": label,
        "n_docs": len(df),
        "recall": round(df["recall"].mean(), 4),
        "precision": round(df["precision"].mean(), 4),
        "f1": round(df["f1"].mean(), 4),
        "cer": round(df["cer"].mean(), 4),
        "wer": round(df["wer"].mean(), 4),
        "length_ratio": round((df["len_ocr"] / df["len_gt"]).mean(), 2),
    }


def main() -> None:
    config = ConfigManager()
    db_path = Path(config["paths"]["sqlite_db"])
    funsd_ann = Path(config["paths"]["sources"]["funsd_annotations"])
    cord_parquet = Path(config["paths"]["sources"]["cord_parquet"])

    with sqlite3.connect(db_path) as conn:
        df = pd.read_sql_query(
            "SELECT doc_id, source, text FROM documents WHERE source IN ('funsd', 'cord')",
            conn,
        )

    results = [
        evaluate(df[df.source == "funsd"], _load_funsd_gt(funsd_ann), "FUNSD (Formulaires)"),
        evaluate(df[df.source == "cord"], _load_cord_gt(cord_parquet), "CORD (Reçus)"),
    ]

    Path("reports").mkdir(exist_ok=True)
    Path("reports/ocr_evaluation.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    log.info("Rapport OCR sauvegardé dans reports/ocr_evaluation.json")


if __name__ == "__main__":
    main()