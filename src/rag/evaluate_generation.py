import json
import os
import time
from pathlib import Path
from dotenv import load_dotenv

from deepeval import evaluate
from deepeval.evaluate import AsyncConfig, CacheConfig, ErrorConfig
from deepeval.evaluate import AsyncConfig, ErrorConfig
from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric
from deepeval.models import GeminiModel
from deepeval.test_case import LLMTestCase

from src.common.config_manager import ConfigManager
from src.common.logger import Logger
from src.rag.generator import answer_question
from src.rag.retrievers.dense import DenseRetriever
from src.rag.retrievers.hybrid import HybridRRFRetriever
from src.rag.retrievers.lexical import BM25Retriever
from src.rag.retrievers.reranker import HybridRerankRetriever

load_dotenv()
log = Logger(__name__)

EVAL_PATH = Path("data/eval/eval_dataset.json")
CACHE_PATH = Path("data/eval/generated_answers_cache.json")
REPORT_PATH = Path("data/eval/generation_eval_results.json")


def build_judge(cfg: ConfigManager) -> GeminiModel:
    judge_model = cfg.get("generation", {}).get("judge_model", "gemini-3.5-flash-lite")
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY absent from .env")
    return GeminiModel(model=judge_model, api_key=api_key, temperature=0.0)


def generate_all_answers(records: list[dict], retriever, cfg: ConfigManager) -> list[dict]:
    """Step 1: Generate and cache all Groq responses so they never have to be recalculated."""
    if CACHE_PATH.exists():
        log.info(f"Loading cached generator outputs from {CACHE_PATH}")
        return json.loads(CACHE_PATH.read_text(encoding="utf-8"))

    results = []
    for idx, item in enumerate(records, 1):
        query = item["query"]
        log.info(f"[{idx}/{len(records)}] Generating answer for {item.get('eval_id')}...")
        ans = answer_question(query, retriever, cfg=cfg, top_k=5)
        results.append({
            "eval_id": item.get("eval_id"),
            "query_type": item.get("query_type"),
            "is_negative": item.get("is_negative", False),
            "query": query,
            "ground_truth_answer": item.get("ground_truth_answer"),
            "actual_answer": ans.answer,
            "citations": ans.citations,
            "invalid_citations": ans.invalid_citations,
            "abstained": ans.abstained,
            "latency_ms": round(ans.latency_ms, 1),
            "retrieval_context": [c["content"] for c in ans.chunks_used],
        })
        # Incremental backup after each question
        CACHE_PATH.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
        time.sleep(1.5)  # Groq Free Tier RPM Protection (30 RPM max)

    return results


def evaluate_single_case_with_retry(test_case: LLMTestCase, judge: GeminiModel, max_retries: int = 5) -> dict:
    """Step 2: Evaluate one question at a time, with a 65-second backoff in the event of a 429 Gemini error."""
    metrics = [
        FaithfulnessMetric(threshold=0.8, model=judge, include_reason=False),
        AnswerRelevancyMetric(threshold=0.8, model=judge, include_reason=False),
    ]

    for attempt in range(1, max_retries + 1):
        try:
            res = evaluate(
                test_cases=[test_case],
                metrics=metrics,
                async_config=AsyncConfig(run_async=False, max_concurrent=1, throttle_value=5.0),
                cache_config=CacheConfig(use_cache=False, write_cache=False),
                error_config=ErrorConfig(ignore_errors=False),
            )
            scores = {}
            for m in res.test_results[0].metrics_data or []:
                scores[m.name] = {"score": m.score, "passed": m.success}
            return scores
        except Exception as exc:
            err_msg = str(exc)
            if any(k in err_msg.lower() for k in ("429", "resource_exhausted", "rate", "503", "unavailable", "high demand")):
                wait_sec = 20 * attempt if "503" in err_msg else 65 * attempt
                log.warning(f"Transient API error on attempt {attempt}/{max_retries}: {err_msg[:120]}. Sleeping {wait_sec}s...")
                time.sleep(wait_sec)
            else:
                raise

def run_evaluation() -> None:
    cfg = ConfigManager()
    judge = build_judge(cfg)
    records = json.loads(EVAL_PATH.read_text(encoding="utf-8"))

    # The retriever is initialized only if the cache does not yet exist
    retriever = None
    if not CACHE_PATH.exists():
        retriever = HybridRerankRetriever(
            HybridRRFRetriever(DenseRetriever(cfg), BM25Retriever(), cfg),
            cfg,
        )

    all_outputs = generate_all_answers(records, retriever, cfg)
    pos_outputs = [r for r in all_outputs if not r["is_negative"]]
    neg_outputs = [r for r in all_outputs if r["is_negative"]]

    faithfulness_scores, relevancy_scores = [], []
    valid_citations = sum(1 for r in pos_outputs if r["citations"] and not r["invalid_citations"])

    for idx, row in enumerate(pos_outputs, 1):
        if "deepeval" not in row:
            if not (row.get("actual_answer") or "").strip():
                log.warning(f"[{idx}/{len(pos_outputs)}] Empty answer for {row['eval_id']} — scoring 0.0")
                row["deepeval"] = {
                    "Faithfulness": {"score": 0.0, "passed": False},
                    "Answer Relevancy": {"score": 0.0, "passed": False},
                }
            else:
                log.info(f"[{idx}/{len(pos_outputs)}] Judging {row['eval_id']} with Gemini...")
                tc = LLMTestCase(
                    input=row["query"],
                    actual_output=row["actual_answer"],
                    retrieval_context=row["retrieval_context"],
                )
                row["deepeval"] = evaluate_single_case_with_retry(tc, judge)
            # incremantal saves if interrupted
            CACHE_PATH.write_text(json.dumps(all_outputs, indent=2, ensure_ascii=False), encoding="utf-8")
            time.sleep(6.0)# break for rate limit


        for name, data in row["deepeval"].items():
            if "Faithfulness" in name and data["score"] is not None:
                faithfulness_scores.append(data["score"])
            elif "Answer Relevancy" in name and data["score"] is not None:
                relevancy_scores.append(data["score"])

    abstain_hits = sum(1 for r in neg_outputs if r["abstained"])

    summary = {
        "generator_model": cfg.get("generation", {}).get("generator_model"),
        "judge_model": cfg.get("generation", {}).get("judge_model"),
        "num_positive": len(pos_outputs),
        "num_negative": len(neg_outputs),
        "mean_faithfulness": round(sum(faithfulness_scores) / len(faithfulness_scores), 4) if faithfulness_scores else 0.0,
        "mean_answer_relevancy": round(sum(relevancy_scores) / len(relevancy_scores), 4) if relevancy_scores else 0.0,
        "citation_accuracy": round(valid_citations / len(pos_outputs), 4) if pos_outputs else 0.0,
        "abstention_accuracy": round(abstain_hits / len(neg_outputs), 4) if neg_outputs else 0.0,
    }

    REPORT_PATH.write_text(
        json.dumps({"summary": summary, "results": all_outputs}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\n" + "=" * 70)
    print("GENERATION EVALUATION SUMMARY")
    print("=" * 70)
    for k, v in summary.items():
        print(f"  {k:<25}: {v}")
    print("=" * 70)


if __name__ == "__main__":
    run_evaluation()
