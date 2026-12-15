from langchain_text_splitters import RecursiveCharacterTextSplitter
from transformers import AutoTokenizer

from src.common.config_manager import ConfigManager
from src.common.logger import Logger

log = Logger(__name__)

def _get(obj, key: str, default=None):
    """Uniform field access for either a ParsedDocument object or a SQL dict row."""
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)

class DocumentChunker:
    """Splits a ParsedDocument (or SQL row) into structured chunks ready for pgvector."""

    def __init__(self, config: ConfigManager | None = None) -> None:
        self.config = config or ConfigManager()
        rag_cfg = self.config["rag"]

        self.embedding_model = rag_cfg["embedding_model"]           # "BAAI/bge-small-en-v1.5"
        self.narrative_max_chars = rag_cfg["narrative_max_chars"]   # 1200
        self.narrative_overlap = rag_cfg["narrative_overlap"]       # 150
        self.rows_per_subtable = rag_cfg["rows_per_subtable"]       # 8
        self.short_table_max_rows = rag_cfg["short_table_max_rows"] # 15
        self.max_content_tokens = rag_cfg["max_content_tokens"]     # 500 (margin below 512)

        self.tokenizer = AutoTokenizer.from_pretrained(self.embedding_model)
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.narrative_max_chars,
            chunk_overlap=self.narrative_overlap,
            separators=["\n\n", "\n", ". ", " "],
        )

    def chunk_document(self, doc, corpus: str = "reference") -> list[dict]:
        """Generate all sequential chunks for a single document."""
        chunks: list[dict] = []
        for section_idx, section in enumerate(_get(doc, "sections") or []):
            kind = section.get("type")
            if kind == "table":
                chunks.extend(self._chunk_table(doc, section, section_idx, corpus))
            else:
                chunks.extend(self._chunk_text(doc, section, section_idx, corpus))
        for i, c in enumerate(chunks):
            c["chunk_index"] = i
        return chunks

    # -- Narrative, Email, OCR, Structured ----------------------------------

    def _chunk_text(self, doc, section, section_idx: int, corpus: str) -> list[dict]:
        """Split narrative, email, OCR, or structured sections only when exceeding max chars."""
        raw = (section.get("text") or "").strip()
        if not raw:
            return []
        context = self._text_context(section)
        parts = [raw] if len(raw) <= self.narrative_max_chars else self.splitter.split_text(raw)
        out = []
        for i, part in enumerate(parts):
            content = f"{context}\n\n{part}".strip() if context else part
            out.append(self._build_chunk(
                doc, section, section_idx, corpus,
                suffix=f"c{i:02d}",
                chunk_type=section.get("type", "narrative"),
                content=content,
            ))
        return out

    def _text_context(self, section) -> str:
        """Build a short section/page header prefix to preserve citation context."""
        title = section.get("section_title") or ""
        start = section.get("page_start")
        end = section.get("page_end") or start
        if title and start:
            page = f"p. {start}" if start == end else f"p. {start}-{end}"
            return f"Section: {title} ({page})"
        return f"Section: {title}" if title else (f"Page {start}" if start else "")

    # -- Tables --------------------------------------------------------------

    def _chunk_table(self, doc, section, section_idx: int, corpus: str) -> list[dict]:
        """Dispatch table sections between Markdown-only, short per-row, and long sub-table strategies."""
        rows = section.get("rows") or []
        if not rows:
            return self._chunk_text(doc, section, section_idx, corpus)
        if len(rows) <= self.short_table_max_rows:
            return self._short_table(doc, section, section_idx, corpus, rows)
        return self._long_table(doc, section, section_idx, corpus, rows)

    def _short_table(self, doc, section, section_idx, corpus, rows) -> list[dict]:
        """Short table: emit 1 global context chunk plus 1 atomic chunk per row."""
        out = [self._table_global(doc, section, section_idx, corpus)]
        for row_idx, row in enumerate(rows):
            out.append(self._build_chunk(
                doc, section, section_idx, corpus,
                suffix=f"r{row_idx:03d}",
                chunk_type="table_row",
                content=self._row_content(section, row),
                metadata={"row_index": row_idx},
            ))
        return out

    def _long_table(self, doc, section, section_idx, corpus, rows) -> list[dict]:
        """Long table: emit 1 global context chunk plus row-batched sub-tables with repeated headers."""
        out = [self._table_global(doc, section, section_idx, corpus)]
        step = self.rows_per_subtable
        for sub_idx, start in enumerate(range(0, len(rows), step)):
            sub = rows[start:start + step]
            out.append(self._build_chunk(
                doc, section, section_idx, corpus,
                suffix=f"s{sub_idx:03d}",
                chunk_type="table_sub",
                content=self._subtable_content(section, sub, start, start + len(sub) - 1),
                metadata={"row_start": start, "row_end": start + len(sub) - 1},
            ))
        return out

    def _table_global(self, doc, section, section_idx: int, corpus: str) -> dict:
        """Full table overview marked as context-only so granular row/sub-table chunks rank first."""
        markdown = (section.get("text") or "").strip()
        title = section.get("table_title") or section.get("section_title") or ""
        headers = " | ".join(h for h in (section.get("headers") or []) if h)
        content = f"Table: {title}\nColumns: {headers}\n\n{markdown}".strip()
        meta = {"is_context_only": True}
        if len(self.tokenizer.encode(content, add_special_tokens=False)) > self.max_content_tokens:
            meta["truncated"] = True
        return self._build_chunk(
            doc, section, section_idx, corpus,
            suffix="g",
            chunk_type="table_global",
            content=content,
            metadata=meta,
        )

    def _row_content(self, section, row: list) -> str:
        """Format a single table row prefixed with its table title and column headers."""
        title = section.get("table_title") or section.get("section_title") or ""
        headers = section.get("headers") or []
        cells = [str(c).strip() for c in row if str(c).strip()]
        return (
            f"Table: {title}\n"
            f"Columns: {' | '.join(h for h in headers if h)}\n"
            f"Row: {' | '.join(cells)}"
        )

    def _subtable_content(self, section, sub_rows, start: int, end: int) -> str:
        """Format a batch of table rows prefixed with the table title and column headers."""
        title = section.get("table_title") or section.get("section_title") or ""
        headers = section.get("headers") or []
        body = "\n".join("  " + " | ".join(str(c).strip() for c in r) for r in sub_rows)
        return (
            f"Table: {title} (rows {start}-{end})\n"
            f"Columns: {' | '.join(h for h in headers if h)}\n"
            f"Rows:\n{body}"
        )

    # -- Chunk Builder ---

    def _truncate(self, content: str) -> str:
        """Hard-cap content at max_content_tokens to stay safely inside the embedder window."""
        ids = self.tokenizer.encode(content, add_special_tokens=False)
        if len(ids) <= self.max_content_tokens:
            return content
        return self.tokenizer.decode(ids[:self.max_content_tokens]).strip()

    def _build_chunk(self, doc, section, section_idx: int, corpus: str,
                     suffix: str, chunk_type: str, content: str,
                     metadata: dict | None = None) -> dict:
        """Construct a normalized chunk dictionary with exact token count and merged metadata."""
        content = self._truncate(content)
        token_count = len(self.tokenizer.encode(content, add_special_tokens=False))
        doc_id = _get(doc, "doc_id")
        doc_meta = _get(doc, "doc_metadata") or _get(doc, "metadata") or {}
        if not isinstance(doc_meta, dict):
            doc_meta = {}
        return {
            "chunk_id": f"{corpus}_{doc_id}_s{section_idx:02d}_{suffix}",
            "chunk_type": chunk_type,
            "section_title": section.get("section_title"),
            "page_start": section.get("page_start"),
            "page_end": section.get("page_end"),
            "chunk_token_count": token_count,
            "content": content,
            "chunk_metadata": {
                "doc_id": doc_id,
                "source_dataset": _get(doc, "source_dataset"),
                "category": _get(doc, "category"),
                "file_format": _get(doc, "file_format"),
                **doc_meta,
                **(metadata or {}),
            },
            "embedding_model": self.embedding_model,
        }