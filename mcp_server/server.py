"""MCP v2 server exposing DocIntel capabilities as standardized tools over stdio.
Run: python -m mcp_server.server
"""

import logging
import os
import sys
import traceback
from pathlib import Path

# 1. Add project root to PYTHONPATH before any local import
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

# 2. Silence progress bars & patch tqdm before ML libraries load so Windows stdio never crashes
os.environ["TQDM_DISABLE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import tqdm
import tqdm.auto

_DEVNULL = open(os.devnull, "w", encoding="utf-8")
_orig_tqdm_init = tqdm.tqdm.__init__

def _silent_tqdm_init(self, *args, **kwargs):
    kwargs["disable"] = True
    kwargs["file"] = _DEVNULL
    _orig_tqdm_init(self, *args, **kwargs)

tqdm.tqdm.__init__ = _silent_tqdm_init
tqdm.auto.tqdm.__init__ = _silent_tqdm_init

# 3. Redirect logs & accidental import prints away from MCP JSON-RPC stdout
Path("logs").mkdir(exist_ok=True)
_LOG_FILE = open("logs/mcp_server.log", "a", encoding="utf-8", buffering=1)
_REAL_STDOUT = sys.stdout
sys.stdout = _LOG_FILE
sys.stderr = _LOG_FILE
sys.__stderr__ = _LOG_FILE

logging.basicConfig(stream=_LOG_FILE, level=logging.INFO, force=True)

from mcp.server.mcpserver import MCPServer
from mcp_server import tools

# Restore real stdout for MCPServer JSON-RPC communication
sys.stdout = _REAL_STDOUT

mcp = MCPServer("doc-intel", version="1.0.0")

def _safe(fn, *args, **kwargs):
    """Return a clean JSON error dict instead of failing the MCP call."""
    try:
        return fn(*args, **kwargs)
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()[-1200:]}

@mcp.tool()
def classify_document(text: str) -> dict:
    """Classify a text into financial, administrative, operational, or knowledge_reference."""
    return _safe(tools.classify_document, text)

@mcp.tool()
def search_documents(query: str, corpus: str = "reference", top_k: int = 5) -> list[dict] | dict:
    """Retrieve the top-k document chunks matching a natural-language query."""
    return _safe(tools.search_documents, query, corpus=corpus, top_k=top_k)

@mcp.tool()
def answer_question(query: str, corpus: str = "reference", top_k: int = 5) -> dict:
    """Answer a question strictly from indexed documents with inline [N] citations."""
    return _safe(tools.answer_question, query, corpus=corpus, top_k=top_k)

@mcp.tool()
def ingest_document(file_path: str) -> dict:
    """Ingest a file from data/uploads/ into the production corpus: parse, classify, and index."""
    return _safe(tools.ingest_document, file_path)

if __name__ == "__main__":
    mcp.run()
