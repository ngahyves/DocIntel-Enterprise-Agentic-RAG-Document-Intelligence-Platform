import re
import time
from dataclasses import dataclass, field

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from langsmith import traceable

from src.common.config_manager import ConfigManager
from src.common.logger import Logger
from src.rag.guardrails import enforce_output_guardrails, sanitize_chunk_text

load_dotenv()
log = Logger(__name__)

ABSTAIN_TEXT = "Information not found in the provided documents."

SYSTEM_PROMPT = f"""Answer using ONLY the context below. Each chunk is tagged, [2], etc.
Cite sources inline using standard ASCII brackets like [1] or [2]. Never use full-width brackets like 【1】 and never invent tags.
Tables are formatted as "Columns: A | B | C" followed by rows like "Row: value_a | value_b | value_c". To answer questions about table data, match the row values against the column headers.
If the context does not contain the answer, reply with: {ABSTAIN_TEXT}"""


@dataclass
class Answer:
    query: str
    answer: str
    citations: list[dict]
    abstained: bool
    chunks_used: list[dict] = field(default_factory=list)
    latency_ms: float = 0.0
    invalid_citations: list[str] = field(default_factory=list)


@traceable(name="answer_question")
def answer_question(query: str, retriever, cfg: ConfigManager | None = None,
                     top_k: int = 5, corpus: str = "reference", filters: dict | None = None) -> Answer:
    t0 = time.perf_counter()
    cfg = cfg or ConfigManager()
    gen_cfg = cfg.get("generation", {})
    model = gen_cfg.get("generator_model", "openai/gpt-oss-20b")

    chunks, _ = retriever.retrieve(query, top_k=top_k, corpus=corpus)
    if not chunks:
        log.warning(f"No chunks retrieved for query={query!r}")
        return Answer(
            query=query,
            answer=ABSTAIN_TEXT,
            citations=[],
            abstained=True,
            latency_ms=(time.perf_counter() - t0) * 1000,
        )

    # Strip control tokens from chunks before sending them to the LLM
    context = "\n\n".join(
        f"[{i}] (chunk_id={c.chunk_id} | section={c.section_title} | page={c.page_start})\n"
        f"{sanitize_chunk_text(c.content)}"
        for i, c in enumerate(chunks, start=1)
    )

    llm = ChatGroq(
        model=model,
        temperature=0.0,
        max_tokens=512,
        timeout=30.0,
    )
    log.info(f"Generating answer with model={model} on {len(chunks)} chunks")
    resp = llm.invoke([
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=f"Context:\n{context}\n\nQuestion: {query}"),
    ])
    text = (resp.content or "").strip()

    # Parse citations (accept both ASCII [] and full-width 【】)
    cited = {int(m) for m in re.findall(r"[\[\u3010](\d+)[\]\u3011]", text)}
    citations = [
        {
            "index": i,
            "chunk_id": c.chunk_id,
            "section_title": c.section_title,
            "page": c.page_start,
        }
        for i, c in enumerate(chunks, 1)
        if i in cited
    ]
    invalid = [f"[{i}]" for i in sorted(cited) if i < 1 or i > len(chunks)]
    if invalid:
        log.warning(f"Invalid citations {invalid} for query={query!r}")

    abstained = text.rstrip(".") == ABSTAIN_TEXT.rstrip(".")

    # Chunks actually referenced by the LLM — used for the grounding check
    cited_chunks = [
        {"chunk_id": c.chunk_id, "content": c.content}
        for i, c in enumerate(chunks, 1)
        if i in cited
    ]

    # Guardrails: prompt leakage, zero-citation, citation grounding, PII redaction
    text, abstained, reason = enforce_output_guardrails(
        answer_text=text,
        citations=citations,
        cited_chunks=cited_chunks,
        abstained=abstained,
        abstain_text=ABSTAIN_TEXT,
    )
    if reason:
        log.warning(f"Guardrail triggered: {reason}")

    latency_ms = (time.perf_counter() - t0) * 1000
    log.info(f"Done in {latency_ms:.1f} ms | abstained={abstained} | citations={len(citations)}")

    return Answer(
        query=query,
        answer=text,
        citations=citations if not abstained else [],
        abstained=abstained,
        chunks_used=[
            {"chunk_id": c.chunk_id, "score": c.score, "chunk_type": c.chunk_type, "content": c.content}
            for c in chunks
        ],
        latency_ms=latency_ms,
        invalid_citations=invalid,
    )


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

    test_queries = [
        # 1. Positive question (must be answered with citations, [1]...)
        "Which business simulation game was developed by David Mullich in 1980?",
        # 2. Negative question (should result in abstention)
        "What was Apple Inc.'s quarterly iPhone revenue in Q4 2025?",
    ]

    for q in test_queries:
        print("\n" + "=" * 70)
        res = answer_question(q, retriever, cfg=cfg)
        pprint(res)