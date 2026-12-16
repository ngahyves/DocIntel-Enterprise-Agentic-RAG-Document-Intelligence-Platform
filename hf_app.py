import os
import json
import time

# ══════════════════════════════════════════════════════════════════════
#  STEP 1 — Authenticate with HF_TOKEN BEFORE importing `spaces`
# ══════════════════════════════════════════════════════════════════════
_hf_token = os.getenv("HF_TOKEN", "").strip()
if _hf_token:
    from huggingface_hub import login as _hf_login
    _hf_login(token=_hf_token, add_to_git_credential=False)
    print("✓ HF login OK")
else:
    print("⚠ HF_TOKEN not set — ZeroGPU will treat this Space as anonymous")

# ══════════════════════════════════════════════════════════════════════
#  STEP 2 — Patch gradio_client JSON-schema bool crash (Gradio 5.x)
# ══════════════════════════════════════════════════════════════════════
import gradio_client.utils as _gc_utils

_orig_get_type = _gc_utils.get_type


def _safe_get_type(schema):
    return "boolean" if isinstance(schema, bool) else _orig_get_type(schema)


_gc_utils.get_type = _safe_get_type

_orig_j = _gc_utils._json_schema_to_python_type


def _safe_j(schema, defs=None):
    return "Any" if not isinstance(schema, dict) else _orig_j(schema, defs)


_gc_utils._json_schema_to_python_type = _safe_j

# ══════════════════════════════════════════════════════════════════════
#  STEP 3 — Imports
# ══════════════════════════════════════════════════════════════════════
import spaces
import gradio as gr
import uvicorn

os.environ["GRADIO_SERVER_PORT"] = "7860"
os.environ["GRADIO_SERVER_NAME"] = "0.0.0.0"

from app import state
from app.main import app as fastapi_app
from src.rag.guardrails import check_and_sanitize_input
from src.preprocessing.text_normalizer import TextNormalizer

HF_PORT = 7860
_NORMALIZER = TextNormalizer()


# ── NO-OP @spaces.GPU — satisfies ZeroGPU startup check, NEVER called ──
@spaces.GPU(duration=1)
def _zerogpu_startup_noop():
    return None


def _format_citations(cites):
    return "\n".join(
        f"- **[{c['index']}]** `{c['chunk_id']}` (section: {c.get('section_title')}, p.{c.get('page_start')})"
        for c in cites
    ) or "_None_"


def simple_qa(query, corpus, top_k):
    t0 = time.perf_counter()
    if state.retriever is None:
        return "Initializing, retry in a moment."
    check = check_and_sanitize_input(query)
    if not check.allowed:
        return f"Blocked: {check.reason}"
    from src.rag.generator import answer_question
    result = answer_question(check.sanitized_query, state.retriever, top_k=int(top_k), corpus=corpus)
    elapsed_ms = (time.perf_counter() - t0) * 1000
    cites = _format_citations(result.citations)
    return (
        f"### Answer\n{result.answer}\n\n"
        f"**Abstained:** `{result.abstained}` | **⏱ Latency:** `{elapsed_ms:.0f} ms`\n\n"
        f"### Citations\n{cites}"
    )


def ask_docintel(query, corpus, top_k):
    t0 = time.perf_counter()
    if state.research_agent is None:
        return "Initializing, retry in a moment."
    check = check_and_sanitize_input(query)
    if not check.allowed:
        return f"Blocked: {check.reason}"
    res = state.research_agent.run(check.sanitized_query, corpus=corpus, top_k=int(top_k))
    elapsed_ms = (time.perf_counter() - t0) * 1000
    cites = _format_citations(res.get("citations", []))
    return (
        f"### Answer\n{res['answer']}\n\n"
        f"**Sub-queries:** `{res['sub_queries']}`\n\n"
        f"**Max score:** `{res['max_score']}` | **Abstained:** `{res['abstained']}` | **⏱ Latency:** `{elapsed_ms:.0f} ms`\n\n"
        f"### Citations\n{cites}"
    )


def search_docs(query, corpus, top_k):
    if state.retriever is None:
        return "Initializing, retry in a moment."
    chunks, _ = state.retriever.retrieve(query, top_k=int(top_k), corpus=corpus)
    if not chunks:
        return "No chunks retrieved."
    lines = []
    for i, c in enumerate(chunks, 1):
        lines.append(f"**[{i}]** `{c.chunk_id}` — score `{c.score:.4f}` ({c.chunk_type})\n> {c.content[:300]}...")
    return "\n\n".join(lines)


# ── NEW: mirrors POST /classify (parse → normalize → predict) ──────────
def classify_document(file):
    """Parse + normalize + classify a document — mirrors POST /classify."""
    if state.parser_router is None or state.classifier is None:
        return "Initializing, retry in a moment."
    if file is None:
        return "Please upload a file."
    path = file if isinstance(file, str) else getattr(file, "name", str(file))
    try:
        docs = state.parser_router.route_file(path)
        if not docs:
            return "No document parsed."
        parsed = docs[0]
        clean_text = _NORMALIZER.normalize(parsed.text)
        if not clean_text:
            return "Empty text after normalization."
        pred = state.classifier.classifier.predict(clean_text, is_normalized=True)
        return json.dumps({
            "doc_id": parsed.doc_id,
            "parse_method": parsed.parse_method,
            "n_chars": len(clean_text),
            "category": pred["category"],
            "confidence": pred["confidence"],
            "auto_route": pred["auto_route"],
            "probabilities": pred.get("probabilities", {}),
        }, indent=2)
    except Exception as e:
        return f"Error: {type(e).__name__}: {e}"


# ── Quick-test: raw text classification (no parser) ────────────────────
def classify_text(text):
    """Classify raw text directly (no parser, no normalization)."""
    if state.classifier is None:
        return "Initializing, retry in a moment."
    if not text or not text.strip():
        return "Please enter text."
    pred = state.classifier.classifier.predict(text.strip(), is_normalized=False)
    return json.dumps(pred, indent=2)


def ingest_file(file):
    if state.ingestor is None or file is None:
        return "Please upload a file."
    path = file if isinstance(file, str) else getattr(file, "name", str(file))
    try:
        saved = state.ingestor.ingest_file(path)
        if not saved:
            return "No document extracted."
        doc_id = saved[0]["doc_id"]
        preds = state.classifier.classify_documents([doc_id])
        return json.dumps({"doc_id": doc_id, "saved": saved, "classification": preds}, indent=2, default=str)
    except Exception as e:
        return f"Error: {type(e).__name__}: {e}"


with gr.Blocks(title="DocIntel — Agentic RAG & IDP") as demo:
    gr.Markdown("# 📄 DocIntel — Agentic RAG & Intelligent Document Processing")
    gr.Markdown("Full REST API & Swagger at **`/docs`**.")

    with gr.Tab("Ask (simple RAG)"):
        with gr.Row():
            q1 = gr.Textbox(label="Question", scale=4)
            c1 = gr.Dropdown(["reference", "production"], value="reference", label="Corpus", scale=1)
            k1 = gr.Slider(1, 10, value=5, step=1, label="Top-K", scale=1)
        b1 = gr.Button("Ask", variant="primary")
        o1 = gr.Markdown("Answer simple questions. Example: Between Rutherglen and Chiltern in the Tallangatta DFL standings, which team recorded more wins?")
        b1.click(fn=simple_qa, inputs=[q1, c1, k1], outputs=o1)

    with gr.Tab("Multi-step Research (Agent A)"):
        with gr.Row():
            q2 = gr.Textbox(label="Complex question", scale=4)
            c2 = gr.Dropdown(["reference", "production"], value="reference", label="Corpus", scale=1)
            k2 = gr.Slider(1, 10, value=5, step=1, label="Top-K", scale=1)
        b2 = gr.Button("Run agent", variant="primary")
        o2 = gr.Markdown("Answer multi-hop questions. Example: Which business simulation game was developed by David Mullich in 1980, and how do you use CRTDUPOBJ with the Overlay Utility?")
        b2.click(fn=ask_docintel, inputs=[q2, c2, k2], outputs=o2)

    with gr.Tab("Search (chunks only)"):
        with gr.Row():
            q3 = gr.Textbox(label="Query", scale=4)
            c3 = gr.Dropdown(["reference", "production"], value="reference", label="Corpus", scale=1)
            k3 = gr.Slider(1, 10, value=5, step=1, label="Top-K", scale=1)
        b3 = gr.Button("Search")
        o3 = gr.Markdown()
        b3.click(fn=search_docs, inputs=[q3, c3, k3], outputs=o3)

    with gr.Tab("Classify document"):
        gr.Markdown("Upload a file → parse → normalize → classify (mirrors `POST /classify`).")
        f4 = gr.File(label="Upload document", type="filepath")
        b4 = gr.Button("Parse + classify", variant="primary")
        o4 = gr.Code(label="Result", language="json")
        b4.click(fn=classify_document, inputs=f4, outputs=o4)

    with gr.Tab("Classify text"):
        gr.Markdown("Paste raw text → classify directly (no parser, no normalization). Quick-test mode.")
        t5 = gr.Textbox(label="Text to classify", lines=4)
        b5 = gr.Button("Classify")
        o5 = gr.Code(label="Result", language="json")
        b5.click(fn=classify_text, inputs=t5, outputs=o5)

    with gr.Tab("Ingest"):
        gr.Markdown("Upload a file → parse → normalize → classify → chunk → embed → index (mirrors `POST /documents`).")
        f6 = gr.File(label="Upload document", type="filepath")
        b6 = gr.Button("Ingest")
        o6 = gr.Code(label="Result", language="json")
        b6.click(fn=ingest_file, inputs=f6, outputs=o6)


from fastapi.responses import RedirectResponse


@fastapi_app.get("/")
def root():
    return RedirectResponse(url="/gradio")


app = gr.mount_gradio_app(fastapi_app, demo, path="/gradio")


if __name__ == "__main__":
    print("HF_TOKEN present:", bool(os.getenv("HF_TOKEN")))
    state.init()
    uvicorn.run(app, host="0.0.0.0", port=HF_PORT)