"""End-to-end demonstration of the DocumentRoutingAgent.
Run: python -m scripts.demo_routing_agent

Tests 5 real scenarios in a single process (MemorySaver requires it):
  1. Auto-route (high confidence → indexed)
  2. HITL approve (low confidence → human approves → indexed)
  3. HITL reject  (low confidence → human rejects → rejected)
  4. HITL correct (low confidence → human corrects category → indexed with new category)
  5. list_pending_reviews (list, verify, then close the thread)

The classifier is mocked in every scenario for determinism — the real ONNX model
is tested separately in `tests/test_api.py` and `tests/test_routing_agent.py`.
Temp files and DB rows created during the demo are deleted in `_cleanup()`.
"""

import json
from pathlib import Path
from unittest.mock import patch

from sqlalchemy import text

from src.agents.routing_agent import DocumentRoutingAgent
from src.common.database import engine
from src.rag.indexer import VectorIndexer

TEST_DIR = Path("data/files_test")


# ─── Helpers ─────────────────────────────────────────────────────────────
def _make_files() -> dict[str, Path]:
    """Create deterministic test files long enough to produce at least one chunk."""
    TEST_DIR.mkdir(parents=True, exist_ok=True)

    # Clear invoice — long enough to pass the 20-token minimum in the chunker
    auto = TEST_DIR / "_demo_clear_invoice.json"
    auto.write_text(json.dumps({
        "invoice_number": "INV-DEMO-001",
        "vendor": "Acme Corporation",
        "client": "Globex International",
        "issue_date": "2024-03-15",
        "due_date": "2024-04-15",
        "currency": "EUR",
        "line_items": [
            {"description": "Consulting services for Q1 2024", "quantity": 20, "unit_price": 150.00, "total": 3000.00},
            {"description": "Software license renewal annual", "quantity": 1, "unit_price": 2500.00, "total": 2500.00},
            {"description": "Technical support hours", "quantity": 10, "unit_price": 200.00, "total": 2000.00},
        ],
        "subtotal": 7500.00,
        "tax": 1500.00,
        "total": 9000.00,
        "payment_terms": "Net 30 days from invoice date",
        "bank_details": {"iban": "FR7630006000011234567890189", "bic": "AGRIFRPP"},
    }, indent=2))

    # HITL files — enough words to produce at least one chunk, and the contents
    # differ so the chunker produces distinct chunks for each scenario.
    hitl_approve = TEST_DIR / "_demo_hitl_approve.txt"
    hitl_approve.write_text(
        "This document contains ambiguous content that the classifier cannot confidently route. "
        "It mentions financial figures, administrative procedures, and operational workflows "
        "all at once, which makes the category prediction uncertain. A human reviewer should "
        "examine it and confirm whether it belongs in the financial, administrative, or "
        "operational category before indexing it into the production corpus."
    )

    hitl_reject = TEST_DIR / "_demo_hitl_reject.txt"
    hitl_reject.write_text(
        "This document appears to be corrupted or off-topic. It contains snippets of multiple "
        "unrelated subjects and does not belong to any of the supported categories. The reviewer "
        "should reject it to prevent it from polluting the retrieval index used by the RAG pipeline."
    )

    hitl_correct = TEST_DIR / "_demo_hitl_correct.txt"
    hitl_correct.write_text(
        "This document was predicted as operational by the classifier but it actually contains "
        "financial statements, invoice numbers, and accounting totals. A human reviewer should "
        "correct the category to financial so that downstream retrieval queries on financial "
        "data return the correct chunks from this document."
    )

    return {
        "auto": auto,
        "approve": hitl_approve,
        "reject": hitl_reject,
        "correct": hitl_correct,
    }


def _classifier_return(category: str, confidence: float, auto_route: bool) -> list[dict]:
    """Deterministic classifier output for the demo."""
    status = "classified" if auto_route else "requires_review"
    return [{
        "category": category,
        "confidence": confidence,
        "auto_route": auto_route,
        "status": status,
        "probabilities": {category: confidence},
    }]


def _purge_old_demo_docs() -> None:
    """Delete leftover demo docs from previous runs before starting."""
    with engine.begin() as conn:
        conn.execute(text(
            "DELETE FROM ingested_documents WHERE file_name LIKE '_demo_%' "
            "OR doc_id LIKE '%_demo_%'"
        ))


def _cleanup(files: dict[str, Path], doc_ids: list[str]) -> None:
    """Delete DB rows and temp files created during the demo."""
    if doc_ids:
        with engine.begin() as conn:
            conn.execute(
                text("DELETE FROM ingested_documents WHERE doc_id = ANY(:ids)"),
                {"ids": doc_ids},
            )
    for f in files.values():
        f.unlink(missing_ok=True)


def _result(ok: bool, label: str, detail: str = "") -> dict:
    status = "✅" if ok else "❌"
    print(f"{status} {label}" + (f" — {detail}" if detail else ""))
    return {"label": label, "ok": ok, "detail": detail}


# ─── Scenarios ───────────────────────────────────────────────────────────
def scenario_auto_route(agent, path: Path) -> tuple[dict, str]:
    """High confidence → auto-indexed without HITL."""
    with patch.object(
        agent.classifier, "classify_documents",
        return_value=_classifier_return("financial", 0.95, auto_route=True),
    ):
        r = agent.start(str(path))

    ok = r["status"] == "indexed" and not r["requires_human_review"]
    return _result(ok, "Auto-route (high confidence)", f"status={r['status']}"), r["doc_id"]


def scenario_hitl_approve(agent, path: Path) -> tuple[dict, str]:
    with patch.object(
        agent.classifier, "classify_documents",
        return_value=_classifier_return("financial", 0.55, auto_route=False),
    ):
        r = agent.start(str(path))

    if not r["requires_human_review"]:
        return _result(False, "HITL approve", "HITL did not trigger"), r["doc_id"]

    final = agent.resume(r["thread_id"], action="approve")
    ok = final["status"] == "indexed"
    return _result(ok, "HITL approve", f"{r['status']} -> {final['status']}"), r["doc_id"]


def scenario_hitl_reject(agent, path: Path) -> tuple[dict, str]:
    with patch.object(
        agent.classifier, "classify_documents",
        return_value=_classifier_return("financial", 0.55, auto_route=False),
    ):
        r = agent.start(str(path))

    if not r["requires_human_review"]:
        return _result(False, "HITL reject", "HITL did not trigger"), r["doc_id"]

    final = agent.resume(r["thread_id"], action="reject")
    ok = final["status"] == "rejected"
    return _result(ok, "HITL reject", f"{r['status']} -> {final['status']}"), r["doc_id"]


def scenario_hitl_correct(agent, path: Path) -> tuple[dict, str]:
    with patch.object(
        agent.classifier, "classify_documents",
        return_value=_classifier_return("operational", 0.55, auto_route=False),
    ):
        r = agent.start(str(path))

    if not r["requires_human_review"]:
        return _result(False, "HITL correct", "HITL did not trigger"), r["doc_id"]

    final = agent.resume(r["thread_id"], action="correct", category="financial")
    ok = final["status"] == "indexed" and final["category"] == "financial"
    return _result(ok, "HITL correct", f"category -> {final['category']}, status={final['status']}"), r["doc_id"]


def scenario_list_pending(agent) -> tuple[dict, str]:
    """Create a doc that stays pending, verify list_pending_reviews finds it, then close the thread."""
    path = TEST_DIR / "_demo_pending.txt"
    path.write_text(
        "This document is left in the human review queue to demonstrate that "
        "pending reviews can be listed. It contains enough text to be ingested "
        "but the classifier is mocked to return low confidence for this test."
    )

    with patch.object(
        agent.classifier, "classify_documents",
        return_value=_classifier_return("financial", 0.55, auto_route=False),
    ):
        r = agent.start(str(path))

    if not r["requires_human_review"]:
        path.unlink(missing_ok=True)
        return _result(False, "list_pending_reviews", "HITL did not trigger"), ""

    # Persist the pending status (mocked classifier does not touch the DB)
    with engine.begin() as conn:
        conn.execute(
            text("UPDATE ingested_documents SET status = 'requires_review', updated_at = NOW() WHERE doc_id = :id"),
            {"id": r["doc_id"]},
        )

    pending = agent.list_pending_reviews()
    found = r["doc_id"] in {p["doc_id"] for p in pending}

    # Print the full pending list so the reader sees what the reviewer would see
    print(f"\n📋 Pending reviews ({len(pending)}):")
    for p in pending:
        marker = "  ← just created" if p["doc_id"] == r["doc_id"] else ""
        print(
            f"   - {p['doc_id']:<40} | "
            f"{(p.get('category') or '?'):<15} | "
            f"{(p.get('confidence') or 0)*100:5.1f}% | "
            f"{p.get('file_name', '?')}"
            f"{marker}"
        )
    print()

    # Close the thread cleanly so it doesn't stay in requires_review
    agent.resume(r["thread_id"], action="reject")
    path.unlink(missing_ok=True)

    return _result(found, "list_pending_reviews", f"found={found}, total_pending={len(pending)}"), r["doc_id"]

# ─── Main ────────────────────────────────────────────────────────────────
def main() -> int:
    _purge_old_demo_docs()
    files = _make_files()
    created_doc_ids: list[str] = []
    results: list[dict] = []

    print("=" * 78)
    print("DocumentRoutingAgent — end-to-end demo")
    print("=" * 78)

    agent = DocumentRoutingAgent(indexer=VectorIndexer())

    try:
        res, doc_id = scenario_auto_route(agent, files["auto"])
        results.append(res)
        created_doc_ids.append(doc_id)

        res, doc_id = scenario_hitl_approve(agent, files["approve"])
        results.append(res)
        created_doc_ids.append(doc_id)

        res, doc_id = scenario_hitl_reject(agent, files["reject"])
        results.append(res)
        created_doc_ids.append(doc_id)

        res, doc_id = scenario_hitl_correct(agent, files["correct"])
        results.append(res)
        created_doc_ids.append(doc_id)

        res, doc_id = scenario_list_pending(agent)
        results.append(res)
        if doc_id:
            created_doc_ids.append(doc_id)

    finally:
        _cleanup(files, created_doc_ids)

    # Show what remains in the pending queue after cleanup
    # (should be only pre-existing docs from manual tests, not the demo docs)
    remaining = agent.list_pending_reviews()
    print(f"\n📋 Pending reviews after demo cleanup ({len(remaining)}):")
    if not remaining:
        print("   (none)")
    else:
        for p in remaining:
            print(
                f"   - {p['doc_id']:<40} | "
                f"{(p.get('category') or '?'):<15} | "
                f"{(p.get('confidence') or 0)*100:5.1f}% | "
                f"{p.get('file_name', '?')}"
            )

    passed = sum(1 for r in results if r["ok"])
    total = len(results)
    print("\n" + "=" * 78)
    print(f"RESULT: {passed}/{total} scenarios passed")
    print("=" * 78)
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())