import logging
import logging.config
from pathlib import Path
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LOGGING_CONFIG = PROJECT_ROOT / "configs" / "logging.yaml"


def _setup():
    """Load logging config ONCE. Never re-run from Logger.__init__."""
    with open(DEFAULT_LOGGING_CONFIG, "r", encoding="utf-8") as f:
        log_cfg = yaml.safe_load(f)
    for handler in log_cfg.get("handlers", {}).values():
        if "filename" in handler:
            path = PROJECT_ROOT / handler["filename"]
            path.parent.mkdir(parents=True, exist_ok=True)
            handler["filename"] = str(path)
    logging.config.dictConfig(log_cfg)


_setup()  # one time, at module import


class Logger(logging.Logger):
    def __init__(self, name: str):
        super().__init__(name)
        self.__dict__.update(logging.getLogger(name).__dict__)