from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass
class ParsedDocument:
    """A unified output format returned by all parsers in the project."""

    doc_id: str
    source_dataset: str
    file_format: str
    category: str
    text: str
    parse_method: str
    ground_truth_text: str | None = None
    file_path: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
    sections: list[dict[str, Any]] = field(default_factory=list)

    @property
    def char_count(self) -> int:
        return len(self.text)

    @property
    def word_count(self) -> int:
        return len(self.text.split())


class BaseParser(ABC):
    """An abstract interface that every specialized parser must implement."""

    @abstractmethod
    def parse(self, source: Any, **kwargs: Any) -> ParsedDocument:
        """Extracts the content of a document and returns a ParsedDocument."""
        raise NotImplementedError
