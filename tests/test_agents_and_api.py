"""Unit & API integration tests for MultiStepResearchAgent, DocumentRoutingAgent (HITL),
and /agents/* FastAPI endpoints — fully offline and deterministic for CI/CD."""

import os
from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from app import state
from app.main import app
from src.agents.research_agent import MultiStepResearchAgent, QueryPlan
from src.agents.routing_agent import DocumentRoutingAgent
from src.rag.retrievers.base import RetrievedChunk

AUTH_HEADERS = {"X-API-Key": "test_ci_api_key"}


# ─── 1. Agent A: MultiStepResearchAgent Unit Tests ───────────────────────
def test_research_agent_multi_query_and_dedup():
    c1 = RetrievedChunk(
        chunk_id="c1",
        doc_id="d1",
        chunk_type="narrative",
        section_title="Games",
        page_start=1,
        page_end=1,
        content="David Mullich created Windfall in 1980.",
        score=0.91,
    )
    c2 = RetrievedChunk(
        chunk_id="c2",
        doc_id="d2",
        chunk_type="narrative",
        section_title="OS400",
        page_start=2,
        page_end=2,
        content="CRTDUPOBJ duplicates objects into QTEMP.",
        score=0.88,
    )
    c1_dup = RetrievedChunk(
        chunk_id="c1",
        doc_id="d1",
        chunk_type="narrative",
        section_title="Games",
        page_start=1,
        page_end=1,
        content="David Mullich created Windfall in 1980.",
        score=0.65,
    )

    mock_retriever = MagicMock()
    mock_retriever.retrieve.side_effect = [
        ([c1], 10.0),
        ([c1_dup, c2], 12.0),
    ]

    with patch("src.agents.research_agent.ChatGroq") as mock_groq_cls:
        mock_llm = MagicMock()
        mock_planner = MagicMock()
        mock_planner.invoke.return_value = QueryPlan(
            sub_queries=["David Mullich 1980 game", "CRTDUPOBJ command usage"]
        )
        mock_llm.with_structured_output.return_value = mock_planner
        mock_llm.invoke.return_value = MagicMock(
            content=(
                "David Mullich created Windfall in 1980 ["
                + "1], and CRTDUPOBJ copies objects ["
                + "2]."
            )
        )


        mock_groq_cls.return_value = mock_llm

        agent = MultiStepResearchAgent(mock_retriever)
        res = agent.run("Compare Mullich's 1980 game and CRTDUPOBJ.", corpus="reference", top_k=5)

    assert res["abstained"] is False
    assert len(res["sub_queries"]) == 2
    assert res["max_score"] == 0.91
    assert len(res["chunks_used"]) == 2  # c1 deduplicated with higher score 0.91
    assert len(res["citations"]) == 2


def test_research_agent_abstains_below_score_threshold():
    low_chunk = RetrievedChunk(
        chunk_id="c_low",
        doc_id="d9",
        chunk_type="narrative",
        section_title=None,
        page_start=1,
        page_end=1,
        content="Unrelated text.",
        score=0.18,
    )
    mock_retriever = MagicMock()
    mock_retriever.retrieve.return_value = ([low_chunk], 5.0)

    with patch("src.agents.research_agent.ChatGroq") as mock_groq_cls:
        mock_llm = MagicMock()
        mock_planner = MagicMock()
        mock_planner.invoke.return_value = QueryPlan(sub_queries=["Apple Q4 2025 revenue"])
        mock_llm.with_structured_output.return_value = mock_planner
        mock_groq_cls.return_value = mock_llm

        agent = MultiStepResearchAgent(mock_retriever)
        res = agent.run("Apple Q4 2025 revenue?", corpus="reference", top_k=5)

    assert res["abstained"] is True
    assert res["citations"] == []
    # Generator LLM must NOT be invoked when score gate blocks
    mock_llm.invoke.assert_not_called()


# ─── 2. Agent B: DocumentRoutingAgent HITL Interrupt/Resume Tests ────────
def test_routing_agent_hitl_pause_and_resume_actions():
    mock_ingestor = MagicMock()
    mock_ingestor.ingest_file.return_value = [{"doc_id": "doc_hitl_1", "file_name": "ambiguous.pdf"}]

    mock_clf = MagicMock()
    mock_clf.classify_documents.return_value = [
        {
            "doc_id": "doc_hitl_1",
            "category": "financial",
            "confidence": 0.64,
            "auto_route": False,
            "status": "requires_review",
            "probabilities": {"financial": 0.64, "administrative": 0.36},
        }
    ]
    mock_indexer = MagicMock()

    with patch("src.agents.routing_agent.engine") as mock_engine:
        mock_conn = MagicMock()
        mock_conn.execute.return_value.scalar.return_value = "Ambiguous document body text."
        mock_engine.connect.return_value.__enter__.return_value = mock_conn
        mock_engine.begin.return_value.__enter__.return_value = mock_conn

        agent = DocumentRoutingAgent(ingestor=mock_ingestor, classifier=mock_clf, indexer=mock_indexer)

        # 1. Start -> pauses at interrupt()
        paused = agent.start("fake/ambiguous.pdf", thread_id="thread_hitl_test")
        assert paused["requires_human_review"] is True
        assert paused["status"] == "requires_review"
        assert paused["review_payload"]["predicted_category"] == "financial"

        # 2. Resume with 'correct' -> overrides category & indexes
        resumed = agent.resume("thread_hitl_test", action="correct", category="administrative")
        assert resumed["requires_human_review"] is False
        assert resumed["category"] == "administrative"
        assert resumed["status"] == "indexed"
        mock_indexer.index_corpus.assert_called_once_with(corpus="production", doc_ids=["doc_hitl_1"])


# ─── 3. FastAPI /agents/* Endpoints Integration Tests ────────────────────
@pytest.fixture
def api_client(monkeypatch):
    monkeypatch.setenv("API_KEY", "test_ci_api_key")
    mock_research = MagicMock()
    mock_research.run.return_value = {
        "query": "Test multi-hop query?",
        "sub_queries": ["Sub Q1", "Sub Q2"],
        "answer": "Synthesized answer [1].",
        "citations": [{"index": 1, "chunk_id": "c1", "section_title": "S1", "page_start": 1, "page_end": 1}],
        "abstained": False,
        "max_score": 0.92,
        "chunks_used": [{"chunk_id": "c1", "score": 0.92, "chunk_type": "narrative"}],
        "steps": ["decompose: generated 2 sub-queries", "retrieve: 1 unique chunks", "generate: answered"],
        "latency_ms": 45.0,
    }

    mock_routing = MagicMock()
    mock_routing.start.return_value = {
        "thread_id": "route_scan_123",
        "doc_id": "doc_scan_123",
        "file_name": "scan.png",
        "category": "financial",
        "confidence": 0.72,
        "status": "requires_review",
        "requires_human_review": True,
        "review_payload": {"predicted_category": "financial", "confidence": 0.72},
        "steps": ["ingest", "classify"],
        "latency_ms": 30.0,
    }
    mock_routing.resume.return_value = {
        "thread_id": "route_scan_123",
        "doc_id": "doc_scan_123",
        "file_name": "scan.png",
        "category": "financial",
        "confidence": 0.72,
        "status": "indexed",
        "requires_human_review": False,
        "review_payload": None,
        "steps": ["ingest", "classify", "human_review: approved", "index"],
        "latency_ms": 25.0,
    }
    mock_routing.list_pending_reviews.return_value = [
        {
            "doc_id": "doc_scan_123",
            "file_name": "scan.png",
            "category": "financial",
            "confidence": 0.72,
            "updated_at": datetime.now(timezone.utc),
        }
    ]

    with (
        patch.object(state, "init", return_value=None),
        patch.object(state, "research_agent", mock_research),
        patch.object(state, "routing_agent", mock_routing),
    ):
        with TestClient(app) as tc:
            yield tc


def test_agents_endpoints_require_api_key(api_client: TestClient):
    res = api_client.post("/agents/research", json={"query": "Test multi-hop query?"})
    assert res.status_code == 401


def test_post_agents_research_endpoint(api_client: TestClient):
    res = api_client.post(
        "/agents/research",
        json={"query": "Test multi-hop query?", "corpus": "reference", "top_k": 5},
        headers=AUTH_HEADERS,
    )
    assert res.status_code == 200
    body = res.json()
    assert len(body["sub_queries"]) == 2
    assert body["abstained"] is False


def test_post_agents_route_and_resume_flow(api_client: TestClient):
    # 1. Route -> paused for HITL
    route_res = api_client.post(
        "/agents/route",
        files={"file": ("scan.png", b"fake-image-bytes", "image/png")},
        headers=AUTH_HEADERS,
    )
    assert route_res.status_code == 200
    assert route_res.json()["requires_human_review"] is True
    tid = route_res.json()["thread_id"]

    # 2. Resume -> approved & indexed
    resume_res = api_client.post(
        "/agents/resume",
        json={"thread_id": tid, "action": "approve"},
        headers=AUTH_HEADERS,
    )
    assert resume_res.status_code == 200
    assert resume_res.json()["status"] == "indexed"


def test_post_agents_resume_correct_requires_category(api_client: TestClient):
    res = api_client.post(
        "/agents/resume",
        json={"thread_id": "route_scan_123", "action": "correct"},
        headers=AUTH_HEADERS,
    )
    assert res.status_code == 400


def test_get_pending_reviews_endpoint(api_client: TestClient):
    res = api_client.get("/agents/pending-reviews", headers=AUTH_HEADERS)
    assert res.status_code == 200
    assert res.json()["count"] == 1
