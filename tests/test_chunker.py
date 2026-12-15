"""Unit tests for structure-aware DocumentChunker (narrative, short tables, long tables, token cap)."""

from unittest.mock import patch

import pytest

from src.rag.chunker import DocumentChunker


class _DummyTokenizer:
    """Fast whitespace tokenizer stub so CI tests run offline without HuggingFace downloads."""

    def encode(self, text: str, add_special_tokens: bool = False) -> list[str]:
        return text.split()

    def decode(self, token_ids: list[str]) -> str:
        return " ".join(token_ids)


@pytest.fixture
def chunker() -> DocumentChunker:
    with patch("src.rag.chunker.AutoTokenizer.from_pretrained", return_value=_DummyTokenizer()):
        return DocumentChunker()


# ─── 1. Narrative & Section Context Preservation ─────────────────────────
def test_narrative_short_section_preserves_header_and_metadata(chunker: DocumentChunker):
    doc = {
        "doc_id": "doc_fin_01",
        "source_dataset": "custom",
        "category": "financial",
        "file_format": "pdf",
        "sections": [
            {
                "type": "narrative",
                "section_title": "Executive Summary",
                "page_start": 1,
                "page_end": 2,
                "text": "Revenue grew by 18% year-over-year across North America.",
            }
        ],
    }

    chunks = chunker.chunk_document(doc, corpus="reference")
    assert len(chunks) == 1
    c = chunks[0]
    assert c["chunk_id"] == "reference_doc_fin_01_s00_c00"
    assert c["chunk_type"] == "narrative"
    assert c["content"].startswith("Section: Executive Summary (p. 1-2)")
    assert c["chunk_metadata"]["category"] == "financial"


def test_narrative_long_section_splits_with_overlap(chunker: DocumentChunker):
    long_text = ("This is a detailed financial compliance paragraph. " * 60).strip()
    doc = {
        "doc_id": "doc_long",
        "sections": [{"type": "narrative", "section_title": "Compliance", "page_start": 3, "text": long_text}],
    }

    chunks = chunker.chunk_document(doc, corpus="production")
    assert len(chunks) >= 2
    assert all(c["chunk_id"].startswith("production_doc_long_s00_c") for c in chunks)
    assert all("Section: Compliance (p. 3)" in c["content"] for c in chunks)


# ─── 2. Short Table Strategy (<= 15 rows -> 1 global + N table_row) ──────
def test_short_table_emits_global_plus_atomic_rows(chunker: DocumentChunker):
    rows = [
        ["2023-04-30", "SaaS Revenue", "947,143.40"],
        ["2023-05-31", "SaaS Revenue", "1,095,928.91"],
        ["2023-06-30", "SaaS Revenue", "1,210,500.00"],
    ]
    doc = {
        "doc_id": "ocb_025",
        "sections": [
            {
                "type": "table",
                "table_title": "Monthly P&L",
                "headers": ["Date", "Metric", "Amount"],
                "rows": rows,
                "text": "| Date | Metric | Amount |\n| 2023-04-30 | SaaS Revenue | 947,143.40 |",
            }
        ],
    }

    chunks = chunker.chunk_document(doc, corpus="reference")
    assert len(chunks) == 1 + len(rows)

    global_chunk = chunks[0]
    assert global_chunk["chunk_type"] == "table_global"
    assert global_chunk["chunk_metadata"]["is_context_only"] is True

    for idx, row_chunk in enumerate(chunks[1:]):
        assert row_chunk["chunk_type"] == "table_row"
        assert row_chunk["chunk_id"] == f"reference_ocb_025_s00_r{idx:03d}"
        assert "Table: Monthly P&L" in row_chunk["content"]
        assert "Columns: Date | Metric | Amount" in row_chunk["content"]
        assert rows[idx][0] in row_chunk["content"]


# ─── 3. Long Table Strategy (> 15 rows -> 1 global + batched table_sub) ──
def test_long_table_emits_global_plus_batched_subtables(chunker: DocumentChunker):
    rows = [[f"Item_{i}", f"{i * 100} EUR"] for i in range(20)]  # 20 rows -> ceil(20/8) = 3 sub-tables
    doc = {
        "doc_id": "inv_large",
        "sections": [
            {
                "type": "table",
                "table_title": "Line Items",
                "headers": ["Item", "Total"],
                "rows": rows,
                "text": "Full markdown table",
            }
        ],
    }

    chunks = chunker.chunk_document(doc, corpus="production")
    assert len(chunks) == 1 + 3
    assert chunks[0]["chunk_type"] == "table_global"

    sub_chunks = chunks[1:]
    assert all(c["chunk_type"] == "table_sub" for c in sub_chunks)
    assert "Table: Line Items (rows 0-7)" in sub_chunks[0]["content"]
    assert "Table: Line Items (rows 8-15)" in sub_chunks[1]["content"]
    assert "Table: Line Items (rows 16-19)" in sub_chunks[2]["content"]
    assert sub_chunks[2]["chunk_metadata"]["row_start"] == 16
    assert sub_chunks[2]["chunk_metadata"]["row_end"] == 19


# ─── 4. Hard Token Window Cap (<= max_content_tokens) ────────────────────
def test_chunk_hard_caps_at_max_content_tokens(chunker: DocumentChunker):
    huge_text = "word " * 1200
    doc = {
        "doc_id": "huge_doc",
        "sections": [{"type": "ocr", "text": huge_text}],
    }

    chunks = chunker.chunk_document(doc, corpus="reference")
    assert len(chunks) >= 1
    assert all(c["chunk_token_count"] <= chunker.max_content_tokens for c in chunks)
