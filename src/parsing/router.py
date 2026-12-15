from pathlib import Path

from src.common.config_manager import ConfigManager
from src.common.logger import Logger
from src.parsing.base import ParsedDocument
from src.parsing.config_parser import ConfigParser
from src.parsing.email_parser import EmailParser
from src.parsing.excel_parser import ExcelParser
from src.parsing.image_ocr_parser import ImageOCRParser
from src.parsing.pdf_parser import PdfParser

log = Logger(__name__)

class DocumentRouter:
    """Coordinates the 5 specialized parsers (either in batch mode on the dataset or file by file)."""

    def __init__(self, config: ConfigManager | None = None) -> None:
        """Initialize configuration and lazily instantiate specialized parsers on demand."""
        self.config = config or ConfigManager()
        self._email_parser: EmailParser | None = None
        self._config_parser: ConfigParser | None = None
        self._excel_parser: ExcelParser | None = None
        self._ocr_parser: ImageOCRParser | None = None
        self._pdf_parser: PdfParser | None = None

    @property
    def email_parser(self) -> EmailParser:
        if self._email_parser is None:
            self._email_parser = EmailParser(self.config)
        return self._email_parser

    @property
    def config_parser(self) -> ConfigParser:
        if self._config_parser is None:
            self._config_parser = ConfigParser(self.config)
        return self._config_parser

    @property
    def excel_parser(self) -> ExcelParser:
        if self._excel_parser is None:
            self._excel_parser = ExcelParser(self.config)
        return self._excel_parser

    @property
    def ocr_parser(self) -> ImageOCRParser:
        if self._ocr_parser is None:
            self._ocr_parser = ImageOCRParser(self.config)
        return self._ocr_parser

    @property
    def pdf_parser(self) -> PdfParser:
        if self._pdf_parser is None:
            self._pdf_parser = PdfParser(self.config)
        return self._pdf_parser

    def route_file(self, file_path: str | Path, category: str = "unknown") -> list[ParsedDocument]:
        """Parse a single file based on its extension (inference / API mode)."""
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"File not found : {path}")

        ext = path.suffix.lower()

        if ext == ".pdf":
            return [self.pdf_parser._parse_single_pdf(path, category=category, source_dataset="inference")]
        if ext in {".xlsx", ".xlsm"}:
            return [self.excel_parser._parse_file(path, source_dataset="inference")]
        if ext in {".json", ".xml", ".yaml", ".yml", ".php"}:
            doc = self.config_parser._parse_single_file(path, source_dataset="inference")
            return [doc] if doc is not None else []
        if ext == ".eml":
            raw = path.read_text(encoding="utf-8", errors="ignore")
            text, meta = self.email_parser._clean_single_email(raw)
            meta["file_name"] = path.name
            return [
                ParsedDocument(
                    doc_id=f"inference_{path.stem}",
                    source_dataset="inference",
                    file_format="email",
                    category=category,
                    text=text,
                    parse_method="rfc5322_email_parser",
                    file_path=str(path),
                    metadata=meta,
                    sections=[{"section": meta.get("subject", path.stem), "text": text}],
                )
            ]
        if ext == ".csv":
            return self.email_parser.parse(path)
        if ext in {".png", ".jpg", ".jpeg", ".tiff", ".webp"}:
            return [self.ocr_parser._parse_single_image(path, source_dataset="inference")]
        if ext in {".txt", ".md"}:
            text = path.read_text(encoding="utf-8", errors="ignore").strip()
            return [
                ParsedDocument(
                    doc_id=f"inference_{path.stem}",
                    source_dataset="inference",
                    file_format=ext.lstrip("."),
                    category=category,
                    text=text,
                    parse_method="plain_text_parser",
                    file_path=str(path),
                    metadata={"file_name": path.name},
                    sections=[{"section": path.stem, "text": text}] if text else [],
                )
            ]

        raise ValueError(f"Extension not supported by the router : {ext}")

    def parse_all(self) -> list[ParsedDocument]:
        """Runs all parsers on all datasets defined in config.yaml."""
        log.info("=== Start DocumentRouter on all sources ===")
        all_docs: list[ParsedDocument] = []

        all_docs.extend(self.email_parser.parse())
        all_docs.extend(self.config_parser.parse())
        all_docs.extend(self.excel_parser.parse())
        all_docs.extend(self.pdf_parser.parse())
        all_docs.extend(self.ocr_parser.parse(source="all"))

        log.info(f"=== DocumentRouter finished : {len(all_docs)} documents extracted in total ===")
        return all_docs
