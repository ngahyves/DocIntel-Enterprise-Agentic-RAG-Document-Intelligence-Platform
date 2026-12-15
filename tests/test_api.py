"""API integration tests. Requires a live Neon connection and API_KEY in .env."""

import time

import pytest


# ─── 1. System (public) ─────────────────────────────────────────────────
def test_health_returns_200(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] in ("healthy", "degraded", "unhealthy")
    assert set(body["checks"].keys()) == {
        "database", "retriever", "parser", "classifier", "ingestor", "indexer"
    }


def test_metrics_returns_prometheus_format(client):
    r = client.get("/metrics")
    assert r.status_code == 200
    assert "doc_intel_http_requests_total" in r.text


# ─── 2. Auth ────────────────────────────────────────────────────────────
def test_search_without_key_returns_401(client):
    r = client.post("/search", json={"query": "test", "top_k": 3, "corpus": "reference"})
    assert r.status_code == 401


def test_search_with_wrong_key_returns_401(client):
    r = client.post(
        "/search",
        json={"query": "test", "top_k": 3, "corpus": "reference"},
        headers={"X-API-Key": "wrong-key"},
    )
    assert r.status_code == 401


def test_search_with_valid_key_returns_200(client, auth_headers):
    r = client.post(
        "/search",
        json={"query": "revenue 2023", "top_k": 3, "corpus": "reference"},
        headers=auth_headers,
    )
    assert r.status_code == 200


# ─── 3. Input validation ────────────────────────────────────────────────
def test_short_query_returns_422(client, auth_headers):
    r = client.post(
        "/search",
        json={"query": "hi", "top_k": 3, "corpus": "reference"},
        headers=auth_headers,
    )
    assert r.status_code == 422


def test_top_k_out_of_range_returns_422(client, auth_headers):
    r = client.post(
        "/search",
        json={"query": "test query", "top_k": 999, "corpus": "reference"},
        headers=auth_headers,
    )
    assert r.status_code == 422


def test_invalid_corpus_returns_422(client, auth_headers):
    r = client.post(
        "/search",
        json={"query": "test query", "top_k": 3, "corpus": "invalid"},
        headers=auth_headers,
    )
    assert r.status_code == 422


def test_get_unknown_document_returns_404(client, auth_headers):
    r = client.get("/documents/nonexistent_xyz", headers=auth_headers)
    assert r.status_code == 404


# ─── 4. RAG endpoints ───────────────────────────────────────────────────
def test_search_returns_chunks(client, auth_headers):
    r = client.post(
        "/search",
        json={
            "query": "What was the value recorded on 1983-10-31 in the WRMFNS Federal Reserve dataset?",
            "top_k": 3,
            "corpus": "reference",
        },
        headers=auth_headers,
    )
    assert r.status_code == 200
    body = r.json()
    assert len(body["results"]) > 0
    assert "latency_ms" in body


def test_answer_positive_returns_citations(client, auth_headers):
    payload = {
        "query": "Which business simulation game was developed by David Mullich in 1980?",
        "top_k": 5,
        "corpus": "reference",
    }
    r = client.post(
        "/answer",
        json={"request": payload, "body": payload},
        headers=auth_headers,
    )
    assert r.status_code == 200
    body = r.json()
    assert body["abstained"] is False
    assert len(body["citations"]) > 0


def test_answer_negative_abstains(client, auth_headers):
    payload = {
        "query": "What is the capital of Mongolia?",
        "top_k": 5,
        "corpus": "reference",
    }
    r = client.post(
        "/answer",
        json={"request": payload, "body": payload},
        headers=auth_headers,
    )
    assert r.status_code == 200
    body = r.json()
    assert body["abstained"] is True
    assert len(body["citations"]) == 0

# ─── 5. Document lifecycle ──────────────────────────────────────────────
def test_classify_json(client, auth_headers, tmp_path):
    f = tmp_path / "test.json"
    f.write_text('{"invoice_number": "INV-TEST-99", "total": 42.50}')

    with open(f, "rb") as fh:
        r = client.post(
            "/classify",
            files={"file": ("test.json", fh, "application/json")},
            headers=auth_headers,
        )
    assert r.status_code == 200
    body = r.json()
    assert body["category"]
    assert 0 <= body["confidence"] <= 1
    assert body["n_chars"] > 0

