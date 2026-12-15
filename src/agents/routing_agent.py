"""Document validation & routing agent using LangGraph with real Human-in-the-Loop (HITL):
ingests a file into Neon ('parsed'), classifies via ONNX, auto-indexes if confidence >= 0.80,
or pauses via interrupt() ('requires_review') until a human approves, corrects, or rejects."""

import time
from pathlib import Path
from typing import Any, Literal, TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from langsmith import traceable
from sqlalchemy import text

from src.common.config_manager import ConfigManager
from src.common.database import engine
from src.common.logger import Logger
from src.inference.classify_service import DocumentClassificationService
from src.ingestion.ingestor import DocumentIngestor

log = Logger(__name__)

HumanAction = Literal["approve", "correct", "reject"]
VALID_ACTIONS = {"approve", "correct", "reject"}


class RoutingAgentState(TypedDict):
    file_path: str
    doc_id: str
    file_name: str
    text_preview: str
    category: str
    confidence: float
    auto_route: bool
    probabilities: dict[str, float]
    status: str
    human_decision: dict[str, Any] | None
    steps: list[str]


class DocumentRoutingAgent:
    """LangGraph document ingestion, ONNX classification, and HITL review workflow."""

    def __init__(
        self,
        ingestor: DocumentIngestor | None = None,
        classifier: DocumentClassificationService | None = None,
        indexer: Any = None,
        cfg: ConfigManager | None = None,
        checkpointer: Any = None,
    ) -> None:
        self.cfg = cfg or ConfigManager()
        self.ingestor = ingestor or DocumentIngestor(self.cfg)
        model_dir = self.cfg.get("models", {}).get(
            "classifier_onnx_dir", "models/classifier/distilbert_onnx"
        )
        self.classifier = classifier or DocumentClassificationService(str(model_dir))
        self.indexer = indexer
        self.checkpointer = checkpointer or MemorySaver()
        self.graph = self._build_graph()
        log.info("DocumentRoutingAgent initialized with LangGraph checkpointer.")

    def _ingest_node(self, state: RoutingAgentState) -> dict[str, Any]:
        """Ingest a document and normalize"""
        file_path = state["file_path"]
        steps = list(state.get("steps", []))
        t0 = time.perf_counter()
        log.info(f"[Node:ingest] Ingesting file={file_path!r}")

        saved = self.ingestor.ingest_file(file_path)
        if not saved:
            raise ValueError(f"No readable document extracted from {file_path}")

        if len(saved) > 1:
            log.warning(
                f"[Node:ingest] File produced {len(saved)} documents; "
                f"only the first ({saved[0]['doc_id']}) is processed by this agent."
            )

        first = saved[0]
        doc_id = first["doc_id"]

        #Retrieve the cleaned text of the document
        with engine.connect() as conn:
            clean_text = (
                conn.execute(
                    text("SELECT clean_text FROM ingested_documents WHERE doc_id = :id"),
                    {"id": doc_id},
                ).scalar()
                or ""
            )

        elapsed_ms = (time.perf_counter() - t0) * 1000
        steps.append(f"ingest: saved doc_id={doc_id} as 'parsed'")
        log.info(f"[Node:ingest] Done in {elapsed_ms:.1f} ms | doc_id={doc_id} | chars={len(clean_text)}")

        return {
            "doc_id": doc_id,
            "file_name": first["file_name"],
            "text_preview": clean_text[:600],
            "status": "parsed",
            "steps": steps,
        }

    def _classify_node(self, state: RoutingAgentState) -> dict[str, Any]:
        """Classify the document with fine tuned DistilBERT"""
        doc_id = state["doc_id"]
        steps = list(state.get("steps", []))
        t0 = time.perf_counter()
        log.info(f"[Node:classify] Classifying doc_id={doc_id}")

        preds = self.classifier.classify_documents([doc_id])
        if not preds:
            raise RuntimeError(f"Classification returned no result for doc_id={doc_id}")

        pred = preds[0]
        elapsed_ms = (time.perf_counter() - t0) * 1000
        steps.append(
            f"classify: category={pred['category']} (conf={pred['confidence']:.2%}, status={pred['status']})"
        )
        log.info(
            f"[Node:classify] Done in {elapsed_ms:.1f} ms | doc_id={doc_id} | "
            f"category={pred['category']} | conf={pred['confidence']:.4f} | auto_route={pred['auto_route']}"
        )

        return {
            "category": pred["category"],
            "confidence": pred["confidence"],
            "auto_route": pred["auto_route"],
            "probabilities": pred.get("probabilities", {}),
            "status": pred["status"],
            "steps": steps,
        }

    def _route_by_confidence(self, state: RoutingAgentState) -> str:
        """Route the doc based on the classifier's score"""
        if state["auto_route"]:
            log.info(
                f"[Router:confidence_gate] AUTO-ROUTE PASS (conf={state['confidence']:.4f}) -> 'index'"
            )
            return "index"

        log.warning(
            f"[Router:confidence_gate] LOW CONFIDENCE (conf={state['confidence']:.4f}) -> pausing at 'human_review'"
        )
        return "human_review"

    def _human_review_node(self, state: RoutingAgentState) -> dict[str, Any]:
        """HITL for document requiring a manual review"""
        doc_id = state["doc_id"]
        steps = list(state.get("steps", []))
        log.info(f"[Node:human_review] Interrupting workflow for human review on doc_id={doc_id}")

        decision = interrupt(
            {
                "doc_id": doc_id,
                "file_name": state["file_name"],
                "predicted_category": state["category"],
                "confidence": state["confidence"],
                "probabilities": state["probabilities"],
                "text_preview": state["text_preview"],
                "allowed_actions": ["approve", "correct", "reject"],
            }
        )

        if not decision:
            log.warning(f"[Node:human_review] Empty decision for doc_id={doc_id}; defaulting to 'reject'.")

        action: str = (decision or {}).get("action", "reject")
        if action not in VALID_ACTIONS:
            log.warning(f"[Node:human_review] Invalid action {action!r}; defaulting to 'reject'.")
            action = "reject"

        final_category: str = (decision or {}).get("category") or state["category"]
        log.info(
            f"[Node:human_review] Resumed doc_id={doc_id} | action={action!r} | final_category={final_category!r}"
        )

        if action == "reject":
            with engine.begin() as conn:
                conn.execute(
                    text("""
                        UPDATE ingested_documents
                        SET status = 'rejected', auto_route = FALSE, updated_at = NOW()
                        WHERE doc_id = :id
                    """),
                    {"id": doc_id},
                )
            steps.append("human_review: rejected by reviewer (never indexed)")
            return {
                "status": "rejected",
                "auto_route": False,
                "human_decision": decision,
                "steps": steps,
            }

        with engine.begin() as conn:
            conn.execute(
                text("""
                    UPDATE ingested_documents
                    SET category = :cat, status = 'classified', auto_route = TRUE, updated_at = NOW()
                    WHERE doc_id = :id
                """),
                {"id": doc_id, "cat": final_category},
            )
        steps.append(f"human_review: {action}d as '{final_category}'")
        return {
            "category": final_category,
            "status": "classified",
            "auto_route": True,
            "human_decision": decision,
            "steps": steps,
        }

    def _route_after_review(self, state: RoutingAgentState) -> str:
        """Route after review"""
        if state["status"] == "rejected":
            log.info(f"[Router:post_review] Document {state['doc_id']} rejected -> END")
            return "end"
        log.info(f"[Router:post_review] Document {state['doc_id']} approved -> 'index'")
        return "index"

    def _index_node(self, state: RoutingAgentState) -> dict[str, Any]:
        """Indexing the document for the POSTGRES Neon DB"""
        doc_id = state["doc_id"]
        steps = list(state.get("steps", []))
        t0 = time.perf_counter()
        log.info(f"[Node:index] Indexing doc_id={doc_id} into corpus='production'")

        try:
            with engine.begin() as conn:
                conn.execute(
                    text("UPDATE ingested_documents SET status = 'chunked', updated_at = NOW() WHERE doc_id = :id"),
                    {"id": doc_id},
                )

            if self.indexer is not None:
                self.indexer.index_corpus(corpus="production", doc_ids=[doc_id])
            else:
                log.warning("[Node:index] No indexer instance attached; skipping indexing call.")

            with engine.begin() as conn:
                conn.execute(
                    text("UPDATE ingested_documents SET status = 'indexed', updated_at = NOW() WHERE doc_id = :id"),
                    {"id": doc_id},
                )

            elapsed_ms = (time.perf_counter() - t0) * 1000
            steps.append("index: chunked, embedded, and marked 'indexed'")
            log.info(f"[Node:index] Done in {elapsed_ms:.1f} ms | doc_id={doc_id} -> status='indexed'")
            return {"status": "indexed", "steps": steps}

        except Exception as exc:
            log.error(f"[Node:index] Failed for doc_id={doc_id}: {exc!r}")
            with engine.begin() as conn:
                conn.execute(
                    text("UPDATE ingested_documents SET status = 'failed', updated_at = NOW() WHERE doc_id = :id"),
                    {"id": doc_id},
                )
            steps.append(f"index: FAILED ({type(exc).__name__})")
            return {"status": "failed", "steps": steps}

    def _build_graph(self):
        builder = StateGraph(RoutingAgentState)
        builder.add_node("ingest", self._ingest_node)
        builder.add_node("classify", self._classify_node)
        builder.add_node("human_review", self._human_review_node)
        builder.add_node("index", self._index_node)
        builder.add_edge(START, "ingest")
        builder.add_edge("ingest", "classify")
        builder.add_conditional_edges(
            "classify",
            self._route_by_confidence,
            {"index": "index", "human_review": "human_review"},
        )
        builder.add_conditional_edges(
            "human_review",
            self._route_after_review,
            {"index": "index", "end": END},
        )
        builder.add_edge("index", END)
        return builder.compile(checkpointer=self.checkpointer)

    def list_pending_reviews(self) -> list[dict[str, Any]]:
        """Return all documents currently waiting for human review."""
        with engine.connect() as conn:
            rows = conn.execute(text("""
                SELECT doc_id, file_name, category, confidence, updated_at
                FROM ingested_documents
                WHERE status = 'requires_review'
                ORDER BY updated_at DESC
            """)).mappings().all()
        return [dict(r) for r in rows]

    def _format_output(self, thread_id: str, final_state: dict[str, Any], t0: float) -> dict[str, Any]:
        latency_ms = round((time.perf_counter() - t0) * 1000, 1)

        # LangGraph >= 0.2.53 uses "__interrupt__"; older versions use "interrupt"
        interrupts = final_state.get("__interrupt__") or final_state.get("interrupt") or []
        interrupt_payload = interrupts[0].value if interrupts else None

        return {
            "thread_id": thread_id,
            "doc_id": final_state.get("doc_id", ""),
            "file_name": final_state.get("file_name", ""),
            "category": final_state.get("category"),
            "confidence": final_state.get("confidence"),
            "status": final_state.get("status"),
            "requires_human_review": interrupt_payload is not None,
            "review_payload": interrupt_payload,
            "steps": final_state.get("steps", []),
            "latency_ms": latency_ms,
        }

    @traceable(name="document_routing_agent_start")
    def start(self, file_path: str | Path, thread_id: str | None = None) -> dict[str, Any]:
        t0 = time.perf_counter()
        resolved_path = str(Path(file_path))
        tid = thread_id or f"route_{Path(resolved_path).stem}_{int(time.time() * 1000)}"
        log.info(f"=== Starting DocumentRoutingAgent | thread_id={tid} | file={resolved_path!r} ===")

        initial_state: RoutingAgentState = {
            "file_path": resolved_path,
            "doc_id": "",
            "file_name": Path(resolved_path).name,
            "text_preview": "",
            "category": "",
            "confidence": 0.0,
            "auto_route": False,
            "probabilities": {},
            "status": "ingested",
            "human_decision": None,
            "steps": [],
        }
        final_state = self.graph.invoke(
            initial_state,
            config={"configurable": {"thread_id": tid}, "recursion_limit": 10},
        )
        out = self._format_output(tid, final_state, t0)
        log.info(
            f"=== DocumentRoutingAgent paused/finished | thread_id={tid} | "
            f"status={out['status']} | hitl={out['requires_human_review']} ==="
        )
        return out

    @traceable(name="document_routing_agent_resume")
    def resume(
        self,
        thread_id: str,
        action: HumanAction,
        category: str | None = None,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        log.info(f"=== Resuming DocumentRoutingAgent | thread_id={thread_id} | action={action!r} ===")

        final_state = self.graph.invoke(
            Command(resume={"action": action, "category": category}),
            config={"configurable": {"thread_id": thread_id}, "recursion_limit": 10},
        )
        out = self._format_output(thread_id, final_state, t0)
        log.info(
            f"=== Resumed workflow finished | thread_id={thread_id} | final_status={out['status']} ==="
        )
        return out