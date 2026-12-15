import io
import json
from pathlib import Path
from typing import Any

import pymupdf
from PIL import Image

from src.common.config_manager import ConfigManager
from src.common.logger import Logger
from src.parsing.base import BaseParser, ParsedDocument
from src.parsing.image_ocr_parser import ImageOCRParser

log = Logger(__name__)


class PdfParser(BaseParser):
    """Parses PDF files (native text + structured tables, with OCR as a fallback if the file is scanned)."""

    def __init__(self, config: ConfigManager | None = None) -> None:
        self.config = config or ConfigManager()
        self.min_pdf_chars = self.config["parsing"]["min_pdf_text_chars"]
        self.min_chars = self.config["parsing"]["min_extracted_chars"]
        self.category_map = self.config["categories"]["doclaynet_map"]
        self._ocr_parser: ImageOCRParser | None = None

    def _get_ocr_parser(self) -> ImageOCRParser:
        """Load RapidOCR only if a scanned PDF requires the fallback."""
        if self._ocr_parser is None:
            self._ocr_parser = ImageOCRParser(self.config)
        return self._ocr_parser

    def _detect_page_heading(self, page) -> str:
        """Return the biggest text block on the page as the heading, if it clearly stands out."""
        blocks = page.get_text("dict").get("blocks", [])
        candidates: list[tuple[float, str]] = []
        for b in blocks:
            if b.get("type") != 0:
                continue
            text, max_size = "", 0.0
            for line in b.get("lines", []):
                for span in line.get("spans", []):
                    text += span.get("text", "")
                    max_size = max(max_size, float(span.get("size", 0)))
            text = text.strip()
            # 3-150 chars filters page headers/footers and full paragraphs.
            if text and 3 <= len(text) <= 150:
                candidates.append((max_size, text))

        if not candidates:
            return ""
        candidates.sort(reverse=True)
        top_size, top_text = candidates[0]
        # Require a 15% size gap with the runner-up to avoid picking body text.
        runner_up = candidates[1][0] if len(candidates) > 1 else 0
        return top_text if top_size >= runner_up * 1.15 else ""

    def _extract_tables(self, page, page_idx: int) -> list[dict[str, Any]]:
        """Extract tables as dicts with headers, rows, and markdown text."""
        tabs = list(page.find_tables()) or list(page.find_tables(strategy="text"))
        results: list[dict[str, Any]] = []
        for i, tab in enumerate(tabs):
            data = tab.extract()
            if not data:
                continue
            # Drop fully empty rows, normalise cells to strings.
            cleaned = [
                [str(c).strip() if c is not None else "" for c in row]
                for row in data
                if any(c is not None and str(c).strip() for c in row)
            ]
            if not cleaned or not cleaned[0]:
                continue
            results.append({
                "table_id": f"tbl_{page_idx}_{i}",
                "bbox": pymupdf.Rect(tab.bbox),
                "headers": cleaned[0],
                "rows": cleaned[1:],
                "markdown": tab.to_markdown().strip(),
            })
        return results

    def _text_section(self, text: str, heading: str, page_num: int) -> dict:
        return {
            "type": "narrative",
            "section_title": heading or f"page {page_num}",
            "page_start": page_num,
            "page_end": page_num,
            "text": text,
        }

    def _table_section(self, table: dict, heading: str, page_num: int) -> dict:
        return {
            "type": "table",
            "section_title": heading or f"page {page_num}",
            "table_id": table["table_id"],
            "table_title": None,  # caption detection is unreliable
            "headers": table["headers"],
            "rows": table["rows"],
            "page_start": page_num,
            "page_end": page_num,
            "text": table["markdown"],
        }

    def _page_flow(self, page, tables: list[dict]) -> list[tuple[float, str, Any]]:
        """Text blocks and tables merged by Y position, tables winning on overlap."""
        table_boxes = [t["bbox"] for t in tables]
        flow = []
        for x0, y0, x1, y1, content, _, btype in page.get_text("blocks", sort=True):
            if btype != 0:
                continue
            if any(pymupdf.Rect(x0, y0, x1, y1).intersects(tb) for tb in table_boxes):
                continue
            text = content.strip()
            if text:
                flow.append((y0, "text", text))
        flow += [(t["bbox"].y0, "table", t) for t in tables]
        flow.sort(key=lambda x: x[0])
        return flow

    def _page_sections(self, flow, heading: str, page_num: int) -> tuple[list[dict], str]:
        """Walk the page top-to-bottom: a table closes the running text."""
        sections, parts, buf = [], [], []
        for _, kind, data in flow:
            if kind == "text":
                buf.append(data)
                continue
            if buf:
                s = self._text_section("\n\n".join(buf), heading, page_num)
                sections.append(s)
                parts.append(s["text"])
                buf = []
            s = self._table_section(data, heading, page_num)
            sections.append(s)
            parts.append(s["text"])
        if buf:
            s = self._text_section("\n\n".join(buf), heading, page_num)
            sections.append(s)
            parts.append(s["text"])
        return sections, "\n\n".join(parts)

    def _extract_native_with_tables(
        self, doc: pymupdf.Document
    ) -> tuple[str, list[dict[str, Any]], int]:
        all_text, sections, table_count = [], [], 0
        for page_num, page in enumerate(doc, start=1):
            heading = self._detect_page_heading(page)
            tables = self._extract_tables(page, page_num)
            table_count += len(tables)
            flow = self._page_flow(page, tables)
            page_sections, page_text = self._page_sections(flow, heading, page_num)
            sections.extend(page_sections)
            if page_text:
                all_text.append(page_text)
        return "\n\n".join(all_text).strip(), sections, table_count

    def _extract_via_ocr(self, doc: pymupdf.Document) -> tuple[str, list[dict[str, Any]]]:
        ocr = self._get_ocr_parser()
        pages_text: list[str] = []
        sections: list[dict[str, Any]] = []
        for page_idx, page in enumerate(doc, start=1):
            pix = page.get_pixmap(dpi=150)
            img = Image.open(io.BytesIO(pix.tobytes("png")))
            extracted, _confidence = ocr.extract_text_from_image(img)  # NOTE: returns (text, conf)
            extracted = extracted.strip()
            if extracted:
                pages_text.append(extracted)
                sections.append({
                    "type": "ocr",
                    "section_title": f"page {page_idx}",
                    "page_start": page_idx,
                    "page_end": page_idx,
                    "text": extracted,
                })
        return "\n\n".join(pages_text).strip(), sections

    def _parse_single_pdf(
        self, pdf_path: Path, category: str = "unknown", source_dataset: str = "doclaynet"
    ) -> ParsedDocument:
        with pymupdf.open(pdf_path) as doc:
            page_count = len(doc)
            raw_meta = doc.metadata or {}
            text, sections, table_count = self._extract_native_with_tables(doc)
            parse_method = "pymupdf_native"

            if len(text) < self.min_pdf_chars:
                log.info(f"PDF almost empty ({len(text)} chars), fallback to OCR : {pdf_path.name}")
                text, sections = self._extract_via_ocr(doc)
                table_count = 0
                parse_method = "pymupdf_ocr_fallback"

        # Titles actually detected (not the "page N" fallback), for RAG filtering.
        section_titles = sorted({
            s["section_title"] for s in sections
            if s.get("type") == "narrative" and not s["section_title"].startswith("page ")
        })

        metadata = {
            "file_name": pdf_path.name,
            "page_count": page_count,
            "table_count": table_count,
            "title": (raw_meta.get("title") or "").strip(),
            "author": (raw_meta.get("author") or "").strip(),
            "creation_date": (raw_meta.get("creationDate") or "").strip(),
            "section_titles": section_titles,
        }

        return ParsedDocument(
            doc_id=f"{source_dataset}_{pdf_path.stem}",
            source_dataset=source_dataset,
            file_format="pdf",
            category=category,
            text=text,
            parse_method=parse_method,
            file_path=str(pdf_path),
            metadata=metadata,
            sections=sections,
        )

    def parse(self, source: str | Path | None = None, **kwargs: Any) -> list[ParsedDocument]:
        pdf_dir = Path(source) if source else Path(self.config["paths"]["sources"]["doclaynet_pdfs"])
        meta_dir = Path(self.config["paths"]["sources"]["doclaynet_metadata"])

        if not pdf_dir.exists():
            log.error(f"PDF folder not found : {pdf_dir}")
            raise FileNotFoundError(f"PDF directory not found: {pdf_dir}")

        pdfs = [pdf_dir] if pdf_dir.is_file() else sorted(pdf_dir.glob("*.pdf"))
        log.info(f"Reading of {len(pdfs)} PDF files from {pdf_dir}...")

        docs: list[ParsedDocument] = []
        skipped = 0

        for pdf_path in pdfs:
            meta_path = meta_dir / f"{pdf_path.stem}.json"
            raw_cat = "unknown"
            if meta_path.exists():
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                raw_cat = meta.get("doc_category", "unknown")

            mapped_cat = self.category_map.get(raw_cat, raw_cat)
            parsed_doc = self._parse_single_pdf(pdf_path, category=mapped_cat)

            if len(parsed_doc.text) < self.min_chars:
                skipped += 1
                continue
            docs.append(parsed_doc)

        log.info(f"PdfParser finished : {len(docs)} PDFs extracted ({skipped} ignored).")
        return docs