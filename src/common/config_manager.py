from pathlib import Path
from typing import Any
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"


class ConfigManager(dict):
    """Load config.yaml and retrieve params as a python dict (key-value)"""

    def __init__(self, config_path: str | Path = DEFAULT_CONFIG_PATH) -> None:
        path = Path(config_path)
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        if not path.exists():
            raise FileNotFoundError(f"Config file not found: {path}")

        self.config_path = path
        with open(self.config_path, "r", encoding="utf-8") as f:
            super().__init__(yaml.safe_load(f) or {})
