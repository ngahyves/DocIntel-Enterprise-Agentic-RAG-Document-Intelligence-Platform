import io
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from PIL import Image
from rapidocr_onnxruntime import RapidOCR

from src.common.config_manager import ConfigManager
from src.common.logger import Logger
from src.parsing.base import BaseParser, ParsedDocument

log = Logger(__name__)

class ImageOCRParser(BaseParser):
    """Extract text from images (FUNSD, CORD, or scanned PDF pages) using RapidOCR."""

    # Regex for receipt-like fields. Loose on purpose : the RAG only needs
    # "some date / some amount" to cite, not a perfect extraction (that would
    # require a dedicated NER model — out of scope here).
    DATE_PATTERN = re.compile(r"\b(\d{1,2}[/.-]\d{1,2}[/.-]\d{2,4}|\d{4}-\d{2}-\d{2})\b")
    AMOUNT_PATTERN = re.compile(r"(?:total|montant|amount)[^\d]{0,15}(\d+[.,]\d{2})", re.IGNORECASE)
    TAX_PATTERN = re.compile(r"(?:tva|tax|vat)[^\d]{0,15}(\d+[.,]\d{2})", re.IGNORECASE)

    def __init__(self, config: ConfigManager | None = None) -> None:
        """Initialize RapidOCR engines (detection, angle classification, recognition) from config."""
        self.config = config or ConfigManager()
        self.min_chars = self.config["parsing"]["min_extracted_chars"]
        ocr_cfg = self.config["parsing"]["ocr"]
        self.ocr = RapidOCR(
            use_det=ocr_cfg.get("use_det", True), # Text Detection
            use_cls=ocr_cfg.get("use_cls", True), # Angle Classification
            use_rec=ocr_cfg.get("use_rec", True), # Text Recognition
        )

    def extract_text_from_image(self, image: Image.Image | Path | str) -> tuple[str, float]:
        """Run OCR on a PIL image or file path and return (joined text, mean confidence)."""
        img = Image.open(image).convert("RGB") if isinstance(image, (str, Path)) else image.convert("RGB")
        # Set the maximum dimension to 1600 px to avoid ONNX "bad allocation" errors
        if max(img.size) > 1600:
            img.thumbnail((1600, 1600), Image.Resampling.LANCZOS)

        result, _ = self.ocr(np.array(img))
        if not result:
            return "", 0.0
        # Each element in ocr's result is [bbox, text, confidence_score]
        lines = [item[1].strip() for item in result if len(item) >= 2 and str(item[1]).strip()]
        scores = [float(item[2]) for item in result if len(item) >= 3 and item[2] is not None]
        mean_conf = round(sum(scores) / len(scores), 3) if scores else 0.0
        return "\n".join(lines), mean_conf

    def _extract_receipt_fields(self, text: str) -> dict[str, Any]:
        """Pull a few well-known fields from receipt-like OCR text (heuristic, best-effort)."""
        if not text:
            return {"merchant": None, "dates": [], "total_amount": None, "tax_amount": None}

        first_line = text.split("\n", 1)[0].strip()
        total = self.AMOUNT_PATTERN.search(text)
        tax = self.TAX_PATTERN.search(text)
        return {
            "merchant": first_line or None,       # usually the shop name on receipts
            "dates": self.DATE_PATTERN.findall(text)[:5],
            "total_amount": total.group(1) if total else None,
            "tax_amount": tax.group(1) if tax else None,
        }

    def _build_sections(self, text: str, section_title: str) -> list[dict]:
        """Standard OCR section, shared by every source (upload, FUNSD, CORD)."""
        if not text:
            return []
        return [{
            "type": "ocr",
            "section_title": section_title,
            "page_start": 1,
            "page_end": 1,
            "text": text,
        }]

    def _parse_single_image(
        self, image_path: str | Path, source_dataset: str = "api_upload"
    ) -> ParsedDocument:
        """Parse a single uploaded image file with metadata and page section for inference/RAG."""
        path = Path(image_path)
        if not path.exists():
            raise FileNotFoundError(f"Image file not found: {path}")

        with Image.open(path) as img:
            width, height = img.size
            text, confidence = self.extract_text_from_image(img)

        ext = path.suffix.lower().lstrip(".")
        fields = self._extract_receipt_fields(text)
        return ParsedDocument(
            doc_id=f"{source_dataset}_{path.stem}",
            source_dataset=source_dataset,
            file_format=ext,
            category="image_ocr",
            text=text,
            parse_method="rapidocr",
            file_path=str(path),
            metadata={
                "file_name": path.name,
                "width": width,
                "height": height,
                "ocr_confidence": confidence,
                **fields,
            },
            sections=self._build_sections(text, fields["merchant"] or path.stem),
        )

    def _extract_funsd_gt(self, json_path: Path) -> str:
        """Load the ground-truth form text from a FUNSD JSON annotation file."""
        if not json_path.exists():
            return ""
        data = json.loads(json_path.read_text(encoding="utf-8"))
        blocks = [block.get("text", "").strip() for block in data.get("form", []) if block.get("text")]
        return "\n".join(blocks)

    def _extract_cord_gt(self, gt_raw: str) -> str:
        """Flatten nested CORD JSON ground-truth fields into a single reference string."""
        try:
            parsed = json.loads(gt_raw).get("gt_parse", {})
            words: list[str] = []
            stack: list[Any] = [parsed]

            while stack:
                current = stack.pop()
                if isinstance(current, dict):
                    stack.extend(reversed(list(current.values())))
                elif isinstance(current, list):
                    stack.extend(reversed(current))
                elif current is not None:
                    s = str(current).strip()
                    if s:
                        words.append(s)

            return " ".join(words)
        except Exception:
            return ""

    def parse_funsd(self) -> list[ParsedDocument]:
        """Extract OCR text, ground-truth annotations, and metadata for all FUNSD form images."""
        img_dir = Path(self.config["paths"]["sources"]["funsd_images"])
        ann_dir = Path(self.config["paths"]["sources"]["funsd_annotations"])
        images = sorted(img_dir.glob("*.png"))
        log.info(f"Running OCR on {len(images)} form FUNSD...")

        docs: list[ParsedDocument] = []
        skipped = 0
        for img_path in images:
            ocr_text, confidence = self.extract_text_from_image(img_path)
            if len(ocr_text) < self.min_chars:
                skipped += 1
                continue

            gt_text = self._extract_funsd_gt(ann_dir / f"{img_path.stem}.json")
            docs.append(
                ParsedDocument(
                    doc_id=f"funsd_{img_path.stem}",
                    source_dataset="funsd",
                    file_format="png",
                    category="form",
                    text=ocr_text,
                    parse_method="rapidocr",
                    ground_truth_text=gt_text or None,
                    file_path=str(img_path),
                    metadata={"file_name": img_path.name, "ocr_confidence": confidence},
                    sections=self._build_sections(ocr_text, img_path.stem),
                )
            )

        log.info(f"FUNSD OCR finished : {len(docs)} extracted forms ({skipped} ignored).")
        return docs

    def parse_cord(self) -> list[ParsedDocument]:
        """Stream and OCR all receipt images stored inside the CORD Parquet file."""
        parquet_path = Path(self.config["paths"]["sources"]["cord_parquet"])
        pf = pq.ParquetFile(parquet_path)
        total_rows = pf.metadata.num_rows
        log.info(f"Running OCR on {total_rows} receipts CORD...")

        docs: list[ParsedDocument] = []
        idx = 0

        for batch in pf.iter_batches(batch_size=10, columns=["image"]):
            for img_dict in batch.column("image").to_pylist():
                img_bytes = img_dict["bytes"] if isinstance(img_dict, dict) else img_dict
                with Image.open(io.BytesIO(img_bytes)) as img:
                    text, confidence = self.extract_text_from_image(img)

                if len(text) >= self.min_chars:
                    doc_id = f"cord_{idx:03d}"
                    fields = self._extract_receipt_fields(text)
                    docs.append(
                        ParsedDocument(
                            doc_id=doc_id,
                            source_dataset="cord",
                            file_format="png",
                            category="receipt",
                            text=text,
                            parse_method="rapidocr",
                            file_path=str(parquet_path),
                            metadata={"receipt_index": idx, "ocr_confidence": confidence, **fields},
                            sections=self._build_sections(text, fields["merchant"] or doc_id),
                        )
                    )
                idx += 1

            if idx % 50 == 0 or idx == total_rows:
                log.info(f"Progression CORD OCR : {idx}/{total_rows} receipts processed...")

        log.info(f"CORD OCR finished : {len(docs)} receipts extracted.")
        return docs

    def parse(self, source: str = "all", **kwargs: Any) -> list[ParsedDocument]:
        """Run OCR extraction on 'funsd', 'cord', or both datasets."""
        if source == "funsd":
            return self.parse_funsd()
        if source == "cord":
            return self.parse_cord()
        return self.parse_funsd() + self.parse_cord()
