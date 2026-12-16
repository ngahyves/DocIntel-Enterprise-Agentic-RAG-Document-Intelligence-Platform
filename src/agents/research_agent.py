"""Multi-step research agent using LangGraph: decomposes complex queries into sub-queries,
retrieves & deduplicates chunks via HybridRerankRetriever, gates on reranker score (>= 0.35),
and generates a cited grounded answer with the same guardrails as generator.py."""

import re
import time
from typing import Any, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from langgraph.graph import END, START, StateGraph
from langsmith import traceable
from pydantic import BaseModel, Field

from src.common.config_manager import ConfigManager
from src.common.logger import Logger
from src.rag.generator import ABSTAIN_TEXT, SYSTEM_PROMPT as ANSWER_PROMPT
from src.rag.guardrails import enforce_output_guardrails, sanitize_chunk_text
from src.rag.retrievers.base import RetrievedChunk # Document Retrieval contract

load_dotenv()
log = Logger(__name__)

DECOMPOSE_PROMPT = """You are a search query planner for an enterprise document RAG system.
Break down the user's question into 1 to 3 concise, independent search sub-queries.
Rules:
- If the question is simple and asks about a single fact or entity, return a list with just 1 query (the original question).
- If the question compares entities, spans multiple topics, or requires multiple facts, split it into 2 or 3 focused sub-queries.
- Never generate more than 3 sub-queries."""


class QueryPlan(BaseModel):
    sub_queries: list[str] = Field(
        min_length=1,
        max_length=3,
        description="1 to 3 focused search sub-queries.",
    )


class ResearchAgentState(TypedDict):
    query: str
    corpus: str
    top_k: int
    min_score: float
    sub_queries: list[str]
    chunks: list[RetrievedChunk]
    max_score: float
    answer: str
    citations: list[dict[str, Any]]
    abstained: bool
    steps: list[str]


class MultiStepResearchAgent:
    """LangGraph multi-step RAG agent with query decomposition and reranker score gating.
      Initialize the LLM query planner, generator, score threshold, and compiled LangGraph."""

    MAX_SUB_QUERIES = 3

    def __init__(self, retriever, cfg: ConfigManager | None = None) -> None:
        self.retriever = retriever
        self.cfg = cfg or ConfigManager()
        gen_cfg = self.cfg.get("generation", {})

        self.model = gen_cfg.get("generator_model", "openai/gpt-oss-20b")
        self.min_score = float(gen_cfg.get("min_rerank_score", 0.35))

        self.llm = ChatGroq(
            model=self.model,
            temperature=0.0,
            max_tokens=1500,
            timeout=30.0,
        )
        self.planner_llm = self.llm.with_structured_output(QueryPlan)
        self.graph = self._build_graph()
        log.info(
            f"MultiStepResearchAgent initialized | model={self.model} | min_score={self.min_score}"
        )

    # ─── Node 1: Decompose Query ───
    def _decompose_node(self, state: ResearchAgentState) -> dict[str, Any]:
        """Split a complex question into 1 to 3 deduplicated sub-queries, falling back to the original query on error."""
        query = state["query"]
        steps = list(state.get("steps", []))
        t0 = time.perf_counter()
        log.info(f"[Node:decompose] Planning sub-queries for query={query!r}")

        try:
            plan: QueryPlan = self.planner_llm.invoke([
                SystemMessage(content=DECOMPOSE_PROMPT),
                HumanMessage(content=query),
            ])
            # Deduplicate while preserving order, then cap at MAX_SUB_QUERIES
            seen: set[str] = set()
            deduped: list[str] = []
            for q in plan.sub_queries:
                q = q.strip()
                if q and q.lower() not in seen:
                    seen.add(q.lower())
                    deduped.append(q)
            sub_queries = deduped[: self.MAX_SUB_QUERIES]

            if not sub_queries:
                log.warning("[Node:decompose] Planner returned empty list; falling back to original query.")
                sub_queries = [query]

            elapsed_ms = (time.perf_counter() - t0) * 1000
            steps.append(f"decompose: generated {len(sub_queries)} sub-quer{'y' if len(sub_queries) == 1 else 'ies'}")
            log.info(
                f"[Node:decompose] Done in {elapsed_ms:.1f} ms | count={len(sub_queries)} | sub_queries={sub_queries}"
            )
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000
            log.warning(
                f"[Node:decompose] Structured output failed after {elapsed_ms:.1f} ms ({exc!r}) — fallback to original query."
            )
            sub_queries = [query]
            steps.append("decompose: fallback to original query")

        return {"sub_queries": sub_queries, "steps": steps}

    # ─── Node 2: Multi-Query Retrieval & Deduplication ───
    def _retrieve_node(self, state: ResearchAgentState) -> dict[str, Any]:
        """Run hybrid retrieval for each sub-query, deduplicate chunks by best score, and keep top_k results."""
        sub_queries = state["sub_queries"]
        corpus = state["corpus"]
        top_k = state["top_k"]
        steps = list(state.get("steps", []))
        t0 = time.perf_counter()

        log.info(
            f"[Node:retrieve] Executing retrieval for {len(sub_queries)} sub-queries | corpus={corpus!r} | top_k={top_k}"
        )

        best_by_id: dict[str, RetrievedChunk] = {}
        for idx, sq in enumerate(sub_queries, 1):
            sq_t0 = time.perf_counter()
            hits, _ = self.retriever.retrieve(sq, top_k=top_k, corpus=corpus)
            sq_ms = (time.perf_counter() - sq_t0) * 1000
            sq_top = hits[0].score if hits else 0.0
            log.info(
                f"[Node:retrieve] Sub-query {idx}/{len(sub_queries)} {sq!r} -> {len(hits)} hits "
                f"(top_score={sq_top:.4f}, {sq_ms:.1f} ms)"
            )
            for chunk in hits:
                existing = best_by_id.get(chunk.chunk_id)
                if existing is None or chunk.score > existing.score:
                    best_by_id[chunk.chunk_id] = chunk

        # Save the top-k by subqueries
        effective_k = min(top_k * max(len(sub_queries), 1), 15)
        merged = sorted(best_by_id.values(), key=lambda c: c.score, reverse=True)[:effective_k]
        max_score = merged[0].score if merged else 0.0
        total_ms = (time.perf_counter() - t0) * 1000

        steps.append(f"retrieve: {len(merged)} unique chunks (max_score={max_score:.4f})")
        log.info(
            f"[Node:retrieve] Merged {len(merged)} unique chunks in {total_ms:.1f} ms | "
            f"max_score={max_score:.4f} | chunk_ids={[c.chunk_id for c in merged]}"
        )
        return {"chunks": merged, "max_score": max_score, "steps": steps}

    # ─── Conditional Edge: Score Gating ────
    def _route_by_score(self, state: ResearchAgentState) -> str:
        """Route to 'generate' if the top chunk score meets min_score, otherwise route to 'abstain'."""
        has_chunks = bool(state["chunks"])
        max_score = state["max_score"]
        min_score = state["min_score"]
        if has_chunks and max_score >= min_score:
            log.info(
                f"[Router:score_gate] PASS (max_score={max_score:.4f} >= threshold={min_score:.2f}) -> generate"
            )
            return "generate"
        log.warning(
            f"[Router:score_gate] BLOCK (chunks={len(state['chunks'])}, max_score={max_score:.4f} < {min_score:.2f}) -> abstain"
        )
        return "abstain"

    # ─── Node 3a: Generate Grounded Answer ──
    def _generate_node(self, state: ResearchAgentState) -> dict[str, Any]:
        """Generate a cited answer from sanitized chunks and enforce output guardrails against leakage
          or ungrounded claims."""
        chunks = state["chunks"]
        query = state["query"]
        steps = list(state.get("steps", []))
        t0 = time.perf_counter()

        log.info(f"[Node:generate] Invoking {self.model} on {len(chunks)} chunks...")
        # Sanitize each chunk before sending it to the LLM (indirect prompt injection defense)
        context = "\n\n".join(
            f"[{i}] (chunk_id={c.chunk_id} | section={c.section_title} | page={c.page_start})\n"
            f"{sanitize_chunk_text(c.content)}"
            for i, c in enumerate(chunks, 1)
        )

        try:
            resp = self.llm.invoke([
                SystemMessage(content=ANSWER_PROMPT),
                HumanMessage(content=f"Context:\n{context}\n\nQuestion: {query}"),
            ])
        except Exception as exc:
            log.error(f"[Node:generate] LLM invocation failed: {exc!r}")
            raise

        text = (resp.content or "").strip()
        elapsed_ms = (time.perf_counter() - t0) * 1000

        cited = {int(m) for m in re.findall(r"[\[\u3010](\d+)[\]\u3011]", text)}
        invalid = [f"[{i}]" for i in sorted(cited) if i < 1 or i > len(chunks)]
        if invalid:
            log.warning(f"[Node:generate] Model produced out-of-range citations: {invalid}")

        citations = [
            {
                "index": i,
                "chunk_id": c.chunk_id,
                "section_title": c.section_title,
                "page_start": c.page_start,
                "page_end": c.page_end,
            }
            for i, c in enumerate(chunks, 1)
            if i in cited
        ]

        abstained = text.rstrip(".") == ABSTAIN_TEXT.rstrip(".")

        # Same guardrails as generator.py: leakage, zero-citations, grounding, PII
        cited_chunks = [
            {"chunk_id": c.chunk_id, "content": c.content}
            for i, c in enumerate(chunks, 1)
            if i in cited
        ]
        text, abstained, reason = enforce_output_guardrails(
            answer_text=text,
            citations=citations,
            cited_chunks=cited_chunks,
            abstained=abstained,
            abstain_text=ABSTAIN_TEXT,
        )
        if reason:
            log.warning(f"[Node:generate] Guardrail triggered: {reason}")

        if abstained:
            citations = []

        steps.append(f"generate: answered with {len(citations)} citation(s)")
        log.info(
            f"[Node:generate] Done in {elapsed_ms:.1f} ms | abstained={abstained} | "
            f"citations={[c['chunk_id'] for c in citations]}"
        )
        return {
            "answer": text,
            "citations": citations,
            "abstained": abstained,
            "steps": steps,
        }

    # ─── Node 3b: Abstain Node ─────
    def _abstain_node(self, state: ResearchAgentState) -> dict[str, Any]:
        """Return the standard abstention message without calling the LLM
          when retrieval scores are below threshold."""
        steps = list(state.get("steps", []))
        reason = f"max_score {state['max_score']:.4f} < threshold {state['min_score']:.2f}"
        steps.append(f"abstain: {reason}")
        log.info(f"[Node:abstain] Returning abstention without LLM call ({reason}).")
        return {
            "answer": ABSTAIN_TEXT,
            "citations": [],
            "abstained": True,
            "steps": steps,
        }

    # ─── Compile StateGraph ──────────────────────────────────────────────
    def _build_graph(self):
        """Wire and compile the LangGraph StateGraph nodes and conditional score-gating edges."""
        builder = StateGraph(ResearchAgentState)
        builder.add_node("decompose", self._decompose_node)
        builder.add_node("retrieve", self._retrieve_node)
        builder.add_node("generate", self._generate_node)
        builder.add_node("abstain", self._abstain_node)

        builder.add_edge(START, "decompose")
        builder.add_edge("decompose", "retrieve")
        builder.add_conditional_edges(
            "retrieve",
            self._route_by_score,
            {"generate": "generate", "abstain": "abstain"},
        )
        builder.add_edge("generate", END)
        builder.add_edge("abstain", END)
        return builder.compile()

    @traceable(name="multi_step_research_agent")
    def run(self, query: str, corpus: str = "reference", top_k: int = 5) -> dict[str, Any]:
        """Execute the multi-step research workflow end-to-end with a recursion limit
          and return structured results."""
        t0 = time.perf_counter()
        log.info(f"=== Starting MultiStepResearchAgent | query={query!r} | corpus={corpus!r} ===")
        initial_state: ResearchAgentState = {
            "query": query,
            "corpus": corpus,
            "top_k": top_k,
            "min_score": self.min_score,
            "sub_queries": [],
            "chunks": [],
            "max_score": 0.0,
            "answer": "",
            "citations": [],
            "abstained": False,
            "steps": [],
        }
        try:
            final_state = self.graph.invoke(initial_state, config={"recursion_limit": 10})
        except Exception as exc:
            log.error(
                f"=== MultiStepResearchAgent crashed after {(time.perf_counter() - t0) * 1000:.1f} ms: {exc!r} ==="
            )
            raise

        latency_ms = round((time.perf_counter() - t0) * 1000, 1)
        log.info(
            f"=== Finished in {latency_ms} ms | abstained={final_state['abstained']} "
            f"| citations={len(final_state['citations'])} ==="
        )
        return {
            "query": query,
            "sub_queries": final_state["sub_queries"],
            "answer": final_state["answer"],
            "citations": final_state["citations"],
            "abstained": final_state["abstained"],
            "max_score": round(final_state["max_score"], 4),
            "chunks_used": [
                {"chunk_id": c.chunk_id, "score": c.score, "chunk_type": c.chunk_type}
                for c in final_state["chunks"]
            ],
            "steps": final_state["steps"],
            "latency_ms": latency_ms,
        }


if __name__ == "__main__":
    from pprint import pprint

    from src.rag.retrievers.dense import DenseRetriever
    from src.rag.retrievers.hybrid import HybridRRFRetriever
    from src.rag.retrievers.lexical import BM25Retriever
    from src.rag.retrievers.reranker import HybridRerankRetriever

    cfg = ConfigManager()
    retriever = HybridRerankRetriever(
        HybridRRFRetriever(DenseRetriever(cfg), BM25Retriever(), cfg),
        cfg,
    )
    agent = MultiStepResearchAgent(retriever, cfg)
    for q in [
        "Which business simulation game was developed by David Mullich in 1980, and how do you use CRTDUPOBJ with the Overlay Utility?",
        "What was Apple Inc.'s quarterly iPhone revenue in Q4 2025?",
    ]:
        print("\n" + "=" * 70)
        pprint(agent.run(q, corpus="reference", top_k=5))