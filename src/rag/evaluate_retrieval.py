import json
from collections import defaultdict
from pathlib import Path

from src.common.config_manager import ConfigManager
from src.common.logger import Logger
from src.rag.retrievers.dense import DenseRetriever
from src.rag.retrievers.hybrid import HybridRRFRetriever
from src.rag.retrievers.lexical import BM25Retriever
from src.rag.retrievers.reranker import HybridRerankRetriever

log = Logger(__name__)

EVAL_PATH = Path("data/eval/eval_dataset.json")
REPORT_PATH = Path("data/eval/retrieval_benchmark.json")


def run_benchmark(retriever, pos_items: list[dict], neg_items: list[dict], top_k: int = 5) -> dict:
    log.info(f"Evaluating {retriever.name} ({len(pos_items)} pos, {len(neg_items)} neg)...")
    hits, recalls, mrrs, latencies = [], [], [], []
    pos_scores, neg_scores = [], []
    by_format = defaultdict(list)
    by_type = defaultdict(list)
    missed = []

    for idx, item in enumerate(pos_items, start=1):
        gold = set(item["gold_chunk_ids"])
        results, ms = retriever.retrieve(item["query"], top_k=top_k, corpus="reference")
        latencies.append(ms)
        if results:
            pos_scores.append(results[0].score)

        ret_ids = [r.chunk_id for r in results[:top_k]]
        matched = gold.intersection(ret_ids)

        hit = 1.0 if matched else 0.0
        rec = len(matched) / len(gold)
        mrr = next((1.0 / rank for rank, cid in enumerate(ret_ids, 1) if cid in gold), 0.0)

        hits.append(hit)
        recalls.append(rec)
        mrrs.append(mrr)
        by_format[item.get("expected_format", "unknown")].append(rec)
        by_type[item.get("query_type", "unknown")].append(rec)

        if rec < 1.0:
            missed.append({"eval_id": item["eval_id"], "query": item["query"], "recall": round(rec, 3)})

        if idx % 10 == 0 or idx == len(pos_items):
            log.info(f"  [{retriever.name}] {idx}/{len(pos_items)} positive queries done.")

    for item in neg_items:
        results, ms = retriever.retrieve(item["query"], top_k=top_k, corpus="reference")
        latencies.append(ms)
        neg_scores.append(results[0].score if results else 0.0)

    n = len(pos_items)
    report = {
        "retriever": retriever.name,
        "hit_at_5": round(sum(hits) / n, 4),
        "recall_at_5": round(sum(recalls) / n, 4),
        "mrr_at_5": round(sum(mrrs) / n, 4),
        "latency_ms": round(sum(latencies) / len(latencies), 1),
        "pos_top1_score": round(sum(pos_scores) / len(pos_scores), 4),
        "neg_top1_score": round(sum(neg_scores) / len(neg_scores), 4),
        "recall_by_format": {k: round(sum(v) / len(v), 4) for k, v in sorted(by_format.items())},
        "recall_by_type": {k: round(sum(v) / len(v), 4) for k, v in sorted(by_type.items())},
        "missed": missed,
    }
    log.info(
        f"Finished {retriever.name} -> Hit@5={report['hit_at_5']*100:.1f}%, "
        f"Recall@5={report['recall_at_5']*100:.1f}%, MRR@5={report['mrr_at_5']:.4f}, "
        f"Latency={report['latency_ms']:.1f}ms"
    )
    return report


if __name__ == "__main__":
    data = json.loads(EVAL_PATH.read_text(encoding="utf-8"))
    pos = [x for x in data if x.get("query") and not x.get("is_negative") and x.get("gold_chunk_ids")]
    neg = [x for x in data if x.get("query") and x.get("is_negative")]
    log.info(f"Loaded {len(pos)} positive and {len(neg)} negative queries from {EVAL_PATH}.")

    cfg = ConfigManager()
    log.info("Initializing retrievers (Dense, Lexical BM25, Hybrid RRF, Hybrid + Reranker)...")
    dense = DenseRetriever(cfg)
    lexical = BM25Retriever()
    hybrid = HybridRRFRetriever(dense, lexical, cfg)
    reranker = HybridRerankRetriever(hybrid, cfg)

    reports = [run_benchmark(r, pos, neg) for r in (dense, lexical, hybrid, reranker)]
    REPORT_PATH.write_text(json.dumps(reports, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\n{'Retriever':<38} | {'Hit@5':>6} | {'Rec@5':>6} | {'MRR@5':>6} | {'Lat(ms)':>7} | {'Pos1':>6} | {'Neg1':>6}")
    print("-" * 92)
    for r in reports:
        print(
            f"{r['retriever']:<38} | {r['hit_at_5']*100:5.1f}% | {r['recall_at_5']*100:5.1f}% | "
            f"{r['mrr_at_5']:6.4f} | {r['latency_ms']:7.1f} | {r['pos_top1_score']:6.4f} | {r['neg_top1_score']:6.4f}"
        )

    for r in reports:
        print(f"\n=== {r['retriever']} ===")
        print("Recall@5 by format :", r["recall_by_format"])
        print("Recall@5 by type :", r["recall_by_type"])
        print("missed requests :", [m["eval_id"] for m in r["missed"]])
