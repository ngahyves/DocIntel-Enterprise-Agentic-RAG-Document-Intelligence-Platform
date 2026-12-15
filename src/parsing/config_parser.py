import json
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import yaml

from src.common.config_manager import ConfigManager
from src.common.logger import Logger
from src.parsing.base import BaseParser, ParsedDocument

log = Logger(__name__)


class ConfigParser(BaseParser):
    """Parses configuration files and structured data (JSON, YAML, XML) into key-value pairs."""

    def __init__(self, config: ConfigManager | None = None) -> None:
        self.config = config or ConfigManager()
        self.min_chars = self.config["parsing"]["min_extracted_chars"]

    def _flatten_obj(self, data: Any, prefix: str = "") -> list[str]:
        lines: list[str] = []
        if isinstance(data, dict):
            for k, v in data.items():
                key = f"{prefix}.{k}" if prefix else str(k)
                lines.extend(self._flatten_obj(v, key))
        elif isinstance(data, list):
            for idx, item in enumerate(data):
                key = f"{prefix}[{idx}]" if prefix else f"[{idx}]"
                lines.extend(self._flatten_obj(item, key))
        else:
            lines.append(f"{prefix}: {data}" if prefix else str(data))
        return lines

    def _xml_to_lines(self, elem: ET.Element, prefix: str = "") -> list[str]:
        tag = elem.tag.split("}")[-1]
        key = f"{prefix}.{tag}" if prefix else tag
        lines: list[str] = []

        for attr_k, attr_v in elem.attrib.items():
            lines.append(f"{key}.@{attr_k}: {attr_v}")

        text = (elem.text or "").strip()
        if text:
            lines.append(f"{key}: {text}")

        for child in elem:
            lines.extend(self._xml_to_lines(child, key))
        return lines

    def _parse_single_file(self, file_path: Path, source_dataset: str = "nemotron_structured") -> ParsedDocument | None:
        ext = file_path.suffix.lower().lstrip(".")
        raw = file_path.read_text(encoding="utf-8", errors="ignore")

        if ext == "json":
            data = json.loads(raw)
            root_keys = list(data.keys()) if isinstance(data, dict) else []
            lines = self._flatten_obj(data)
        elif ext in {"yaml", "yml"}:
            data = yaml.safe_load(raw)
            root_keys = list(data.keys()) if isinstance(data, dict) else []
            lines = self._flatten_obj(data)
        elif ext == "xml":
            root = ET.fromstring(raw)
            root_keys = [root.tag.split("}")[-1]]
            lines = self._xml_to_lines(root)
        else:
            raise ValueError(f"Format not supported by ConfigParser : .{ext}")

        text = "\n".join(lines).strip()
        if len(text) < self.min_chars:
            return None

        # Section title : single root key when the file is nested (e.g. XML <response>),
        # otherwise the file stem (flat Nemotron dumps have 20+ top-level keys, none dominant).
        section_title = root_keys[0] if len(root_keys) == 1 else file_path.stem

        return ParsedDocument(
            doc_id=file_path.stem,
            source_dataset=source_dataset,
            file_format=ext,
            category="structured_config",
            text=text,
            parse_method=f"{ext}_parser",
            file_path=str(file_path),
            metadata={
                "file_name": file_path.name,
                "field_count": len(lines),
                "root_keys": root_keys,
            },
            sections=[{"type": "structured", "section_title": section_title, "text": text}],
        )

    def _try_parse(self, file_path: Path) -> ParsedDocument | None:
        """Attempts to parse the text; returns None if an error occurs or if the text is too short."""
        try:
            return self._parse_single_file(file_path)
        except Exception as exc:
            log.warning(f"Reading error {file_path.name} : {exc}")
            return None

    def parse(self, source: str | Path | None = None, **kwargs: Any) -> list[ParsedDocument]:
        target = Path(source) if source else Path(self.config["paths"]["sources"]["system_data_dir"])
        if not target.exists():
            raise FileNotFoundError(f"system_data path not found : {target}")

        files = [target] if target.is_file() else sorted(
            f for f in target.glob("*.*") if f.suffix.lower() in {".json", ".yaml", ".yml", ".xml"}
        )
        log.info(f"ConfigParser reading {len(files)} file from {target}")

        docs = [doc for f in files if (doc := self._try_parse(f))]
        skipped = len(files) - len(docs)

        log.info(f"ConfigParser finished : {len(docs)} documents extracted ({skipped} ignored).")
        return docs


if __name__ == "__main__":
    docs = ConfigParser().parse()
    print(f"Total parsed : {len(docs)} documents")
    if docs:
        sample = next(iter(docs))
        print(f"Example ({sample.doc_id} | {sample.file_format}) :\n{sample.text[:300]}")