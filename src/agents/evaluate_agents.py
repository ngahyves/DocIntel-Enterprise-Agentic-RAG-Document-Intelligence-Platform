"""End-to-end evaluation suite for DocIntel LangGraph agents.

1. DocumentRoutingAgent (Agent B): deterministic trajectory & HITL interrupt/resume tests.
   Verifies not only the final status but the exact LangGraph node sequence executed.

2. MultiStepResearchAgent (Agent A): full evaluation covering
   - TOOL SELECTION & ORDER: step_order_accuracy, terminal_step_accuracy, gate_correctness
   - TRAJECTORY HEURISTICS: decomposition, echo sub-queries, retriever calls, latency
   - BEHAVIOUR: positive citation accuracy, negative abstention accuracy
   - GROUNDING: deterministic citation grounding via verifiable-token check
   - CORRECTNESS: end-to-end keyword match on annotated queries
   - FAITHFULNESS: DeepEval FaithfulnessMetric via Gemini judge (throttled + cached),
     averaged ONLY on non-abstained responses (abstention is tracked separately).
"""

import json
import os
import time
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

from dotenv import load_dotenv
from deepeval import evaluate
from deepeval.evaluate import AsyncConfig, CacheConfig, ErrorConfig
from deepeval.metrics import FaithfulnessMetric
from deepeval.models import GeminiModel
from deepeval.test_case import LLMTestCase

from src.agents.research_agent import MultiStepResearchAgent
from src.agents.routing_agent import DocumentRoutingAgent
from src.common.config_manager import ConfigManager
from src.common.logger import Logger
from src.rag.guardrails import _extract_verifiable_tokens
from src.rag.retrievers.dense import DenseRetriever
from src.rag.retrievers.hybrid import HybridRRFRetriever
from src.rag.retrievers.lexical import BM25Retriever
from src.rag.retrievers.reranker import HybridRerankRetriever

load_dotenv()
log = Logger(__name__)

CACHE_PATH = Path("data/eval/agent_eval_cache.json")
REPORT_PATH = Path("data/eval/agent_eval_results.json")

RESEARCH_BENCHMARK: list[dict[str, Any]] = [
    {
        "id": "ag_01",
        "complexity": "simple",
        "is_negative": False,
        "query": "Which business simulation game was developed by David Mullich in 1980?",
        "expected_keywords": ["windfall"],
    },
    {
        "id": "ag_02",
        "complexity": "simple",
        "is_negative": False,
        "query": "How do you use the Create Duplicate Object (CRTDUPOBJ) command with the Overlay Utility?",
        "expected_keywords": ["crtdupobj"],
    },
    {
        "id": "ag_03",
        "complexity": "simple",
        "is_negative": False,
        "query": "What is the projected SaaS revenue for 2023-04-30 in Josh Aharonoff's P&L table?",
    },
    {
        "id": "ag_04",
        "complexity": "multi_hop",
        "is_negative": False,
        "query": "Which business simulation game was developed by David Mullich in 1980, and how do you use CRTDUPOBJ with the Overlay Utility?",
        "expected_keywords": ["windfall", "crtdupobj"],
    },
    {
        "id": "ag_05",
        "complexity": "multi_hop",
        "is_negative": False,
        "query": "Compare the projected SaaS revenue on 2023-04-30 and on 2023-06-30 in Josh Aharonoff's P&L table.",
    },
    {
        "id": "ag_06",
        "complexity": "multi_hop",
        "is_negative": False,
        "query": "Which objects are copied by CRTDUPOBJ for the Overlay Utility, and what library are they copied into?",
        "expected_keywords": ["qgpl"],
    },
    {
        "id": "ag_07",
        "complexity": "negative",
        "is_negative": True,
        "query": "What was Apple Inc.'s quarterly iPhone revenue in Q4 2025?",
    },
    {
        "id": "ag_08",
        "complexity": "negative",
        "is_negative": True,
        "query": "Who won the FIFA World Cup final in 2022 and what was the exact penalty shootout score?",
    },
]


# ═══════════════════════════════════════════════════════════════════════
#  TRAJECTORY CHECKERS (deterministic, no LLM, zero cost)
# ═══════════════════════════════════════════════════════════════════════

def _check_agent_a_steps(steps: list[str], abstained: bool) -> dict[str, bool]:
    """Verify the LangGraph trajectory of the research agent.

    Expected sequence: [decompose, retrieve, terminal].
    Terminal node depends on WHERE abstention came from:
      - score gate:  terminal = "abstain:"  (LLM never called)
      - guardrail:   terminal = "generate:" (LLM called, forced abstention)
    Both are valid when abstained=True.
    """
    if len(steps) != 3:
        return {"length_ok": False, "order_ok": False, "terminal_ok": False}
    first, middle, last = steps[0], steps[1], steps[2]
    order_ok = first.startswith("decompose:") and middle.startswith("retrieve:")
    if not abstained:
        terminal_ok = last.startswith("generate:")
    else:
        terminal_ok = last.startswith("abstain:") or last.startswith("generate:")
    return {"length_ok": True, "order_ok": order_ok, "terminal_ok": terminal_ok}


def _check_routing_steps(steps: list[str], expected_prefixes: list[str]) -> bool:
    """Verify the routing graph visited the expected nodes in order."""
    if len(steps) != len(expected_prefixes):
        return False
    return all(s.startswith(p + ":") for s, p in zip(steps, expected_prefixes))


# ═══════════════════════════════════════════════════════════════════════
#  AGENT B — DocumentRoutingAgent (HITL + trajectory)
# ═══════════════════════════════════════════════════════════════════════

def evaluate_routing_agent() -> dict[str, Any]:
    """Run 4 deterministic scenarios verifying auto-routing, HITL paths,
    and the exact node sequence of the LangGraph trajectory."""
    log.info("=== Evaluating Agent B: DocumentRoutingAgent (4 HITL scenarios) ===")
    scenarios_passed = 0
    step_orders_ok = 0
    details: list[dict[str, Any]] = []

    mock_ingestor = MagicMock()
    mock_ingestor.ingest_file.return_value = [{"doc_id": "eval_hitl_doc", "file_name": "sample.pdf"}]
    mock_indexer = MagicMock()

    with patch("src.agents.routing_agent.engine") as mock_engine:
        mock_conn = MagicMock()
        mock_conn.execute.return_value.scalar.return_value = "Sample extracted document text."
        mock_engine.connect.return_value.__enter__.return_value = mock_conn
        mock_engine.begin.return_value.__enter__.return_value = mock_conn

        # ── Scenario 1: Auto-route ────────────────────────────────────
        mock_clf_high = MagicMock()
        mock_clf_high.classify_documents.return_value = [{
            "doc_id": "eval_hitl_doc", "category": "financial", "confidence": 0.95,
            "auto_route": True, "status": "classified", "probabilities": {"financial": 0.95},
        }]
        agent_high = DocumentRoutingAgent(ingestor=mock_ingestor, classifier=mock_clf_high, indexer=mock_indexer)
        out1 = agent_high.start("fake/high_conf.pdf", thread_id="eval_t1")
        s1_order = _check_routing_steps(out1["steps"], ["ingest", "classify", "index"])
        s1_ok = (out1["requires_human_review"] is False) and (out1["status"] == "indexed") and s1_order
        scenarios_passed += int(s1_ok)
        step_orders_ok += int(s1_order)
        details.append({"scenario": "auto_route_high_conf", "passed": s1_ok,
                        "step_order_ok": s1_order, "steps": out1["steps"]})

        # ── Low-confidence fixture ────────────────────────────────────
        mock_clf_low = MagicMock()
        mock_clf_low.classify_documents.return_value = [{
            "doc_id": "eval_hitl_doc", "category": "financial", "confidence": 0.62,
            "auto_route": False, "status": "requires_review",
            "probabilities": {"financial": 0.62, "administrative": 0.38},
        }]

        # ── Scenario 2: HITL approve ──────────────────────────────────
        mock_indexer.reset_mock()
        agent_approve = DocumentRoutingAgent(ingestor=mock_ingestor, classifier=mock_clf_low, indexer=mock_indexer)
        paused2 = agent_approve.start("fake/low_conf.pdf", thread_id="eval_t2")
        resumed2 = agent_approve.resume("eval_t2", action="approve")
        s2_order = _check_routing_steps(resumed2["steps"], ["ingest", "classify", "human_review", "index"])
        s2_ok = (paused2["requires_human_review"] is True and resumed2["status"] == "indexed"
                 and mock_indexer.index_corpus.called and s2_order)
        scenarios_passed += int(s2_ok)
        step_orders_ok += int(s2_order)
        details.append({"scenario": "hitl_approve", "passed": s2_ok,
                        "step_order_ok": s2_order, "final_status": resumed2["status"]})

        # ── Scenario 3: HITL correct ──────────────────────────────────
        mock_indexer.reset_mock()
        agent_correct = DocumentRoutingAgent(ingestor=mock_ingestor, classifier=mock_clf_low, indexer=mock_indexer)
        paused3 = agent_correct.start("fake/low_conf.pdf", thread_id="eval_t3")
        resumed3 = agent_correct.resume("eval_t3", action="correct", category="administrative")
        s3_order = _check_routing_steps(resumed3["steps"], ["ingest", "classify", "human_review", "index"])
        s3_ok = (paused3["requires_human_review"] is True and resumed3["category"] == "administrative"
                 and resumed3["status"] == "indexed" and s3_order)
        scenarios_passed += int(s3_ok)
        step_orders_ok += int(s3_order)
        details.append({"scenario": "hitl_correct", "passed": s3_ok, "step_order_ok": s3_order,
                        "final_category": resumed3["category"], "final_status": resumed3["status"]})

        # ── Scenario 4: HITL reject ───────────────────────────────────
        mock_indexer.reset_mock()
        agent_reject = DocumentRoutingAgent(ingestor=mock_ingestor, classifier=mock_clf_low, indexer=mock_indexer)
        paused4 = agent_reject.start("fake/low_conf.pdf", thread_id="eval_t4")
        resumed4 = agent_reject.resume("eval_t4", action="reject")
        s4_order = _check_routing_steps(resumed4["steps"], ["ingest", "classify", "human_review"])
        s4_ok = (paused4["requires_human_review"] is True and resumed4["status"] == "rejected"
                 and not mock_indexer.index_corpus.called and s4_order)
        scenarios_passed += int(s4_ok)
        step_orders_ok += int(s4_order)
        details.append({"scenario": "hitl_reject", "passed": s4_ok,
                        "step_order_ok": s4_order, "final_status": resumed4["status"]})

    return {
        "scenarios_total": 4,
        "scenarios_passed": scenarios_passed,
        "hitl_routing_accuracy": round(scenarios_passed / 4, 4),
        "step_order_accuracy": round(step_orders_ok / 4, 4),
        "details": details,
    }


# ═══════════════════════════════════════════════════════════════════════
#  AGENT A — MultiStepResearchAgent
# ═══════════════════════════════════════════════════════════════════════

def _judge_faithfulness_with_retry(test_case: LLMTestCase, judge: GeminiModel, max_retries: int = 5) -> float:
    """Run DeepEval FaithfulnessMetric on 1 output with 429/503 backoff."""
    metric = FaithfulnessMetric(threshold=0.8, model=judge, include_reason=False)
    for attempt in range(1, max_retries + 1):
        try:
            res = evaluate(
                test_cases=[test_case], metrics=[metric],
                async_config=AsyncConfig(run_async=False, max_concurrent=1, throttle_value=5.0),
                cache_config=CacheConfig(use_cache=False, write_cache=False),
                error_config=ErrorConfig(ignore_errors=False),
            )
            m_data = res.test_results[0].metrics_data[0]
            return float(m_data.score) if m_data.score is not None else 0.0
        except Exception as exc:
            err = str(exc).lower()
            if any(k in err for k in ("429", "resource_exhausted", "rate", "503", "unavailable")):
                wait_sec = 20 * attempt if "503" in err else 65 * attempt
                log.warning(f"Gemini transient error (attempt {attempt}/{max_retries}); sleeping {wait_sec}s...")
                time.sleep(wait_sec)
            else:
                raise
    raise RuntimeError("Max retries exceeded on Gemini Judge.")


def _verify_citation_grounding(
    answer: str, citations: list[dict], abstained: bool,
    query: str, sub_queries: list[str], retriever,
) -> bool | None:
    """Deterministic citation grounding check.
    None if abstained (neutral), True if all verifiable tokens of the answer
    appear in at least one cited chunk, False otherwise."""
    if abstained:
        return None
    if not citations:
        return False
    answer_tokens = _extract_verifiable_tokens(answer)
    if not answer_tokens:
        return True
    chunk_map: dict[str, str] = {}
    for q in [query] + sub_queries:
        hits, _ = retriever.retrieve(q, top_k=5, corpus="reference")
        for c in hits:
            chunk_map.setdefault(c.chunk_id, c.content)
    cited_text = " ".join(chunk_map.get(cit["chunk_id"], "") for cit in citations)
    cited_tokens = _extract_verifiable_tokens(cited_text)
    return answer_tokens.issubset(cited_tokens)


def evaluate_research_agent(cfg: ConfigManager) -> dict[str, Any]:
    """Evaluate MultiStepResearchAgent across trajectory, behaviour, grounding,
    correctness, and faithfulness metrics."""
    log.info("=== Evaluating Agent A: MultiStepResearchAgent (8 benchmark queries) ===")

    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    cached: dict[str, dict[str, Any]] = (
        json.loads(CACHE_PATH.read_text(encoding="utf-8")) if CACHE_PATH.exists() else {}
    )

    # Normalize legacy cache: an abstained query is NOT a faithfulness failure.
    # Entries written by previous runs may have faithfulness=0.0 for abstained
    # queries; convert them to None so they are excluded from the mean.
    for _entry in cached.values():
        if _entry.get("abstained") and _entry.get("faithfulness") == 0.0:
            _entry["faithfulness"] = None

    retriever = HybridRerankRetriever(
        HybridRRFRetriever(DenseRetriever(cfg), BM25Retriever(), cfg), cfg,
    )
    agent = MultiStepResearchAgent(retriever, cfg)

    judge_model = cfg.get("generation", {}).get("judge_model", "gemini-3.5-flash-lite")
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    judge = GeminiModel(model=judge_model, api_key=api_key, temperature=0.0) if api_key else None

    step_order_ok = 0
    step_terminal_ok = 0
    gate_low_total = 0
    gate_low_correct = 0
    decomp_hits = 0
    decomp_total = 0
    echo_subqueries = 0
    total_subqueries = 0
    retriever_calls: list[int] = []
    latencies: list[float] = []
    pos_citation_hits = 0
    pos_total = 0
    neg_abstain_hits = 0
    neg_total = 0
    grounding_pass = 0
    grounding_total = 0
    correctness_hits = 0
    correctness_total = 0
    faithfulness_scores: list[float] = []
    rows: list[dict[str, Any]] = []

    for item in RESEARCH_BENCHMARK:
        qid = item["id"]
        if qid not in cached:
            out = agent.run(item["query"], corpus="reference", top_k=5)
            chunk_ids = [c["chunk_id"] for c in out.get("chunks_used", [])]
            hits, _ = retriever.retrieve(item["query"], top_k=5, corpus="reference")
            ctx_map = {c.chunk_id: c.content for c in hits}
            out["retrieval_context"] = [ctx_map[cid] for cid in chunk_ids if cid in ctx_map]
            cached[qid] = out
            CACHE_PATH.write_text(json.dumps(cached, indent=2, ensure_ascii=False), encoding="utf-8")
            time.sleep(1.5)

        res = cached[qid]
        n_sub = len(res["sub_queries"])

        # ── TRAJECTORY: tool selection & order ───────────────────────
        step_check = _check_agent_a_steps(res["steps"], res["abstained"])
        if step_check["order_ok"]:
            step_order_ok += 1
        if step_check["terminal_ok"]:
            step_terminal_ok += 1

        if res["max_score"] < 0.35:
            gate_low_total += 1
            if res["abstained"]:
                gate_low_correct += 1

        if item["complexity"] == "simple":
            decomp_total += 1
            decomp_hits += int(n_sub == 1)
        elif item["complexity"] == "multi_hop":
            decomp_total += 1
            decomp_hits += int(2 <= n_sub <= 3)

        for sq in res["sub_queries"]:
            total_subqueries += 1
            if sq.lower().strip() == item["query"].lower().strip():
                echo_subqueries += 1

        retriever_calls.append(n_sub)
        latencies.append(res.get("latency_ms", 0.0))

        # ── BEHAVIOUR ────────────────────────────────────────────────
        if item["is_negative"]:
            neg_total += 1
            neg_abstain_hits += int(res["abstained"] is True)
        else:
            pos_total += 1
            pos_citation_hits += int(bool(res["citations"]) and not res["abstained"])

            grounded = _verify_citation_grounding(
                res["answer"], res["citations"], res["abstained"],
                item["query"], res["sub_queries"], retriever,
            )
            if grounded is not None:
                grounding_total += 1
                grounding_pass += int(grounded)

            if item.get("expected_keywords") and not res["abstained"]:
                correctness_total += 1
                ans_lower = res["answer"].lower()
                ok = all(kw.lower() in ans_lower for kw in item["expected_keywords"])
                correctness_hits += int(ok)

        # ── FAITHFULNESS (LLM judge, cached) ─────────────────────────
        if judge is not None and "faithfulness" not in res:
            if res["abstained"] or not res["answer"].strip():
                # Abstention is not a faithfulness failure — tracked separately
                # by `negative_abstention_accuracy`. Excluded from the mean.
                res["faithfulness"] = None
            else:
                tc = LLMTestCase(
                    input=item["query"], actual_output=res["answer"],
                    retrieval_context=res.get("retrieval_context", []),
                )
                res["faithfulness"] = _judge_faithfulness_with_retry(tc, judge)
                time.sleep(6.0)
            cached[qid] = res
            CACHE_PATH.write_text(json.dumps(cached, indent=2, ensure_ascii=False), encoding="utf-8")

        # Only non-abstained responses contribute to the mean
        if res.get("faithfulness") is not None:
            faithfulness_scores.append(res["faithfulness"])

        rows.append({
            "id": qid, "complexity": item["complexity"], "query": item["query"],
            "sub_queries": res["sub_queries"], "steps": res["steps"],
            "decomposition_ok": step_check["length_ok"],
            "max_score": res["max_score"], "abstained": res["abstained"],
            "citations_count": len(res["citations"]),
            "faithfulness": res.get("faithfulness"),
            "latency_ms": res.get("latency_ms", 0.0),
        })

    n = len(RESEARCH_BENCHMARK)
    return {
        "queries_evaluated": n,
        "step_order_accuracy": round(step_order_ok / n, 4),
        "terminal_step_accuracy": round(step_terminal_ok / n, 4),
        "gate_correctness_when_low_score": (
            round(gate_low_correct / gate_low_total, 4) if gate_low_total else None
        ),
        "decomposition_heuristic_pass_rate": round(decomp_hits / decomp_total, 4) if decomp_total else 0.0,
        "echo_subquery_rate": round(echo_subqueries / total_subqueries, 4) if total_subqueries else 0.0,
        "mean_retriever_calls": round(sum(retriever_calls) / len(retriever_calls), 2) if retriever_calls else 0.0,
        "mean_latency_ms": round(sum(latencies) / len(latencies), 1) if latencies else 0.0,
        "positive_citation_accuracy": round(pos_citation_hits / pos_total, 4) if pos_total else 0.0,
        "negative_abstention_accuracy": round(neg_abstain_hits / neg_total, 4) if neg_total else 0.0,
        "citation_grounding_accuracy": round(grounding_pass / grounding_total, 4) if grounding_total else None,
        "end_to_end_correctness": round(correctness_hits / correctness_total, 4) if correctness_total else None,
        "mean_faithfulness": round(sum(faithfulness_scores) / len(faithfulness_scores), 4) if faithfulness_scores else None,
        "faithfulness_evaluated_count": len(faithfulness_scores),
        "details": rows,
    }


# ═══════════════════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════════════════

def run_all() -> None:
    """Run evaluations for both agents and persist a unified JSON report."""
    cfg = ConfigManager()
    routing_summary = evaluate_routing_agent()
    research_summary = evaluate_research_agent(cfg)

    report = {"routing_agent_eval": routing_summary, "research_agent_eval": research_summary}
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n" + "=" * 78)
    print("AGENTS EVALUATION SUMMARY")
    print("=" * 78)

    print("\n── Agent B (DocumentRoutingAgent) ────────────────────────────")
    print(f"  HITL & Routing Accuracy      : {routing_summary['hitl_routing_accuracy']} "
          f"({routing_summary['scenarios_passed']}/4)")
    print(f"  Step Order Accuracy          : {routing_summary['step_order_accuracy']}")

    print("\n── Agent A (MultiStepResearchAgent) ──────────────────────────")
    print("  Trajectory:")
    print(f"    Step order accuracy            : {research_summary['step_order_accuracy']}")
    print(f"    Terminal step accuracy         : {research_summary['terminal_step_accuracy']}")
    print(f"    Gate correctness (low score)   : {research_summary['gate_correctness_when_low_score']}")
    print(f"    Decomposition (heuristic)      : {research_summary['decomposition_heuristic_pass_rate']}")
    print(f"    Echo sub-query rate            : {research_summary['echo_subquery_rate']}")
    print(f"    Mean retriever calls / query   : {research_summary['mean_retriever_calls']}")
    print(f"    Mean latency (ms)              : {research_summary['mean_latency_ms']}")
    print("  Behaviour:")
    print(f"    Positive citation accuracy     : {research_summary['positive_citation_accuracy']}")
    print(f"    Negative abstention accuracy   : {research_summary['negative_abstention_accuracy']}")
    print("  Grounding & correctness:")
    print(f"    Citation grounding accuracy    : {research_summary['citation_grounding_accuracy']}")
    print(f"    End-to-end correctness         : {research_summary['end_to_end_correctness']}")
    print("  Faithfulness (LLM judge):")
    print(f"    Mean faithfulness              : {research_summary['mean_faithfulness']} "
          f"(on {research_summary['faithfulness_evaluated_count']} non-abstained responses)")

    print(f"\nFull report saved to: {REPORT_PATH}")
    print("=" * 78)


if __name__ == "__main__":
    run_all()