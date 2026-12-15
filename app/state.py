"""Singletons loaded once at startup, shared by all routers"""

import time
from pathlib import Path

from sqlalchemy import text

from src.common.config_manager import ConfigManager
from src.common.database import engine
from src.common.logger import Logger
from src.ingestion.ingestor import DocumentIngestor


from src.inference.classify_service import DocumentClassificationService
from src.parsing.router import DocumentRouter
from src.rag.indexer import VectorIndexer
from src.rag.retrievers.dense import DenseRetriever
from src.rag.retrievers.lexical import BM25Retriever
from src.rag.retrievers.hybrid import HybridRRFRetriever
from src.rag.retrievers.reranker import HybridRerankRetriever

#Agents
from langgraph.checkpoint.memory import MemorySaver
from src.agents.research_agent import MultiStepResearchAgent
from src.agents.routing_agent import DocumentRoutingAgent

log = Logger(__name__)

retriever: HybridRerankRetriever | None = None
parser_router: DocumentRouter | None = None
classifier: DocumentClassificationService | None = None
ingestor: DocumentIngestor | None = None
indexer: VectorIndexer | None = None
research_agent: MultiStepResearchAgent | None = None
routing_agent: DocumentRoutingAgent | None = None
_checkpointer: MemorySaver | None = None

_ready = {
    "database": False,
    "retriever": False,
    "parser": False,
    "classifier": False,
    "ingestor": False,
    "indexer": False,
}

def get_ready_status() -> dict[str, bool]:
    return dict(_ready)


def init() -> None:
    global ingestor, retriever, parser_router, classifier, indexer, research_agent, routing_agent, _checkpointer
    cfg = ConfigManager()
    for key in _ready:
        _ready[key] = False

    # --- Database ---
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        _ready["database"] = True
        log.info("DB ok")
    except Exception as e:
        log.error(f"DB init failed: {e}")

    # --- Parser router ---
    try:
        parser_router = DocumentRouter()
        _ready["parser"] = True
        log.info("Parser router ok")
    except Exception as e:
        log.error(f"Parser init failed: {e}")

    # --- Classifier ---
    try:
        t0 = time.perf_counter()
        model_path = cfg.get("models", {}).get(
            "classifier_onnx_dir", "models/classifier/distilbert_onnx"
        )
        classifier = DocumentClassificationService(str(model_path))
        _ready["classifier"] = True
        log.info(f"Classifier ok ({time.perf_counter() - t0:.1f}s)")
    except Exception as e:
        log.error(f"Classifier init failed: {e}")

    # --- Retriever ( Dense + BM25 → Hybrid RRF → Rerank) ---
    try:
        t0 = time.perf_counter()
        cfg = ConfigManager()
        dense = DenseRetriever(cfg)
        lexical = BM25Retriever()
        hybrid = HybridRRFRetriever(dense, lexical, cfg)
        retriever = HybridRerankRetriever(hybrid, cfg)
        _ready["retriever"] = True
        log.info(f"Retriever ok ({time.perf_counter() - t0:.1f}s)")
    except Exception as e:
        log.error(f"Retriever init failed: {e}")

    try:
        t0 = time.perf_counter()
        ingestor = DocumentIngestor()
        _ready["ingestor"] = True
        log.info(f"Ingestor ok ({time.perf_counter() - t0:.1f}s)")
    except Exception as e:
        log.error(f"Ingestor init failed: {e}")

    try:
        t0 = time.perf_counter()
        indexer = VectorIndexer()
        _ready["indexer"] = True
        log.info(f"Indexer ok ({time.perf_counter() - t0:.1f}s)")
    except Exception as e:
        log.error(f"Indexer init failed: {e}")

        # ─── Agents (depend on retriever / ingestor / classifier / indexer) ────
    try:
        research_agent = MultiStepResearchAgent(retriever, cfg)
        log.info("Research agent ok")
    except Exception as e:
        log.error(f"Research agent init failed: {e}")

    try:
        _checkpointer = MemorySaver()
        routing_agent = DocumentRoutingAgent(
            ingestor=ingestor,
            classifier=classifier,
            indexer=indexer,
            cfg=cfg,
            checkpointer=_checkpointer,
        )
        log.info("Routing agent ok")
    except Exception as e:
        log.error(f"Routing agent init failed: {e}")