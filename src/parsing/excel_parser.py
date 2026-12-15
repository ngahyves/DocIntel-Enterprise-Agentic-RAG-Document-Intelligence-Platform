from pathlib import Path
import openpyxl

from src.common.config_manager import ConfigManager
from src.common.logger import Logger
from src.parsing.base import BaseParser, ParsedDocument

log = Logger(__name__)


class ExcelParser(BaseParser):
    """Parse les fichiers Excel (.xlsx, .xlsm) via openpyxl en tableaux texte structurés."""

    def __init__(self, config: ConfigManager | None = None) -> None:
        self.config = config or ConfigManager()
        self.max_rows = self.config["parsing"]["max_excel_rows_per_sheet"]
        self.min_chars = self.config["parsing"]["min_extracted_chars"]

    def _parse_file(
        self, file_path: str | Path, doc_id: str | None = None, source_dataset: str = "ocb"
    ) -> ParsedDocument:
        path = Path(file_path)
        if not path.exists():
            log.error(f"Excel file not found : {path}")
            raise FileNotFoundError(f"Excel file not found: {path}")

        wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
        sections: list[dict] = []

        try:
            for sheet_name in wb.sheetnames:
                ws = wb[sheet_name]
                sheet_rows: list[list[str]] = []

                for row_idx, row in enumerate(ws.iter_rows(values_only=True)):
                    if row_idx >= self.max_rows:
                        break
                    cells = [str(c).strip() if c is not None else "" for c in row]
                    if any(cells):
                        sheet_rows.append(cells)

                if not sheet_rows:
                    continue

                # Heuristic : first non-empty row = headers (OCB sheets follow this).
                headers = sheet_rows[0]
                data_rows = sheet_rows[1:]

                # Text fallback (used by the TF-IDF classifier and the previews).
                rows_text = [" | ".join(r) for r in sheet_rows]
                sheet_text = f"### Sheet: {sheet_name}\n" + "\n".join(rows_text)

                sections.append({
                    "type": "table",
                    "section_title": sheet_name,   # the sheet name acts as the section label
                    "table_title": sheet_name,     # identical here, kept for RAG consistency with PDF tables
                    "headers": headers,
                    "rows": data_rows,
                    "text": sheet_text,
                })
        finally:
            wb.close()

        full_text = "\n\n".join(s["text"] for s in sections).strip()
        ext = path.suffix.lower().lstrip(".")

        return ParsedDocument(
            doc_id=doc_id or f"{source_dataset}_{path.stem}",
            source_dataset=source_dataset,
            file_format=ext,
            category="spreadsheet",
            text=full_text,
            parse_method="openpyxl_excel_parser",
            file_path=str(path),
            metadata={"file_name": path.name, "sheets": [s["section_title"] for s in sections]},
            sections=sections,
        )

    def parse(self, source: str | Path | None = None, **kwargs) -> list[ParsedDocument]:
        target = Path(source) if source else Path(self.config["paths"]["sources"]["ocb_dir"])
        if not target.exists():
            log.error(f"OCB file not found : {target}")
            raise FileNotFoundError(f"OCB path not found: {target}")

        files = [target] if target.is_file() else sorted(
            f for f in target.rglob("*") if f.is_file() and f.suffix.lower() in {".xlsx", ".xlsm"}
        )
        log.info(f"Reading of {len(files)} excel file from {target}")

        documents: list[ParsedDocument] = []
        skipped = 0

        for idx, file_path in enumerate(files):
            try:
                doc = self._parse_file(file_path, doc_id=f"ocb_{idx:03d}_{file_path.stem}")
                if len(doc.text) < self.min_chars:
                    skipped += 1
                    log.debug(f"classifier ignored (too short) : {len(doc.text)} chars) : {file_path.name}")
                    continue
                documents.append(doc)
            except Exception as e:
                skipped += 1
                log.warning(f"Excel read error on {file_path.name} : {e}")

        log.info(f"ExcelParser finished : {len(documents)} classifiers extracted ({skipped} ignored).")
        return documents