import re
from email import policy
from email.parser import Parser
from pathlib import Path

import pandas as pd

from src.common.config_manager import ConfigManager
from src.common.logger import Logger
from src.parsing.base import BaseParser, ParsedDocument

log = Logger(__name__)


class EmailParser(BaseParser):
    """Parse the Enron CSV file using the standard RFC-5322 parser (useful headers + cleaned-up body)."""

    # Headers kept for the RAG: needed to filter (from/date) and cite (subject).
    # Cc / Message-ID / Reply-To are sparse in Enron but useful for future .eml files.
    HEADER_FIELDS = ("From", "To", "Cc", "Date", "Subject", "Message-ID", "Reply-To")

    def __init__(self, config: ConfigManager | None = None) -> None:
        self.config = config or ConfigManager()
        self.min_chars = self.config["parsing"]["min_extracted_chars"]
        self._rfc_parser = Parser(policy=policy.default)

    def _clean_single_email(self, raw_message: str) -> tuple[str, dict[str, str]]:
        msg = self._rfc_parser.parsestr(str(raw_message))

        header_lines: list[str] = []
        metadata: dict[str, str] = {}
        for field in self.HEADER_FIELDS:
            val = re.sub(r"\s+", " ", (msg.get(field) or "")).strip()
            if val:
                header_lines.append(f"{field}: {val}")
                # Normalize key: "Message-ID" -> "message_id"
                metadata[field.lower().replace("-", "_")] = val

        body = msg.get_payload()
        if not isinstance(body, str):
            body = str(body)

        body = body.replace("\r\n", "\n")
        body = re.sub(r"[ \t]{2,}", " ", body)
        body = re.sub(r"\n{3,}", "\n\n", body).strip()

        headers_block = "\n".join(header_lines)
        full_text = f"{headers_block}\n\n{body}".strip() if headers_block else body
        return full_text, metadata

    def parse(self, source: str | Path | None = None, **kwargs) -> list[ParsedDocument]:
        csv_path = Path(source) if source else Path(self.config["paths"]["sources"]["enron_csv"])
        if not csv_path.exists():
            log.error(f"Enron file not found : {csv_path}")
            raise FileNotFoundError(f"Enron CSV not found: {csv_path}")

        df = pd.read_csv(csv_path)
        log.info(f"Reading of {len(df)} emails from {csv_path}")

        documents: list[ParsedDocument] = []
        skipped = 0

        for idx, row in df.iterrows():
            clean_text, meta = self._clean_single_email(row.get("message", ""))

            if len(clean_text) < self.min_chars:
                skipped += 1
                log.debug(f"Email ignored (too short) : {len(clean_text)} chars) at index {idx}")
                continue

            doc_id = f"enron_{idx:03d}"
            subject = meta.get("subject", doc_id)
            documents.append(
                ParsedDocument(
                    doc_id=doc_id,
                    source_dataset="enron",
                    file_format="email",
                    category="email",
                    text=clean_text,
                    parse_method="rfc5322_email_parser",
                    file_path=str(row.get("file", csv_path)),
                    metadata=meta,
                    sections=[{"type": "email", "section_title": subject, "text": clean_text}],
                )
            )

        log.info(f"EmailParser finished : {len(documents)} extracted email ({skipped} ignored).")
        return documents