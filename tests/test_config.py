from pathlib import Path
from src.common.config_manager import ConfigManager
from src.common.logger import Logger


def test_config_loads_correctly():
    config = ConfigManager()

    # Check that the main sections exist and that access via brackets / .get() works
    assert isinstance(config, dict)
    assert config["project"]["name"] == "doc_intel"
    assert config["parsing"]["min_pdf_text_chars"] == 30
    assert config.get("project", {}).get("seed") == 42

def test_logger_writes_to_file():
    log = Logger(__name__)
    test_msg = "Smoke Test: ConfigManager and Logger Are Operational !"

    log.info(test_msg)
    log.debug("DEBUG message recorded only in the log file.")

    log_file = Path("logs/doc_intel.log")
    assert log_file.exists(), "The file `logs/doc_intel.log` was not created."

    content = log_file.read_text(encoding="utf-8")
    assert test_msg in content, "The log.info message was not written to logs/doc_intel.log."


if __name__ == "__main__":
    test_config_loads_correctly()
    test_logger_writes_to_file()
    print("All tests (ConfigManager + Logger) passed successfully!")
