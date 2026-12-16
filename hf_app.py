import os
import json
import time

# ══════════════════════════════════════════════════════════════════════
#  STEP 1 — Authenticate with HF_TOKEN BEFORE importing `spaces`
# ══════════════════════════════════════════════════════════════════════
# ZeroGPU reads the authenticated identity at decorator-init time.
# If login() is called AFTER `import spaces`, the app stays anonymous
# and falls back to the shared anonymous pool (~2 min per IP).
# Add HF_TOKEN as a Secret in the Space Settings:
#   Settings → Variables and secrets → Secrets → HF_TOKEN
_hf_token = os.getenv("HF_TOKEN", "").strip()
if _hf_token:
    from huggingface_hub import login as _hf_login
    _hf_login(token=_hf_token, add_to_git_credential=False)
    print("✓ HF login OK (ZeroGPU will bill the owner's quota)")
else:
    print("⚠ HF_TOKEN not set — ZeroGPU will treat this Space as anonymous")

# ══════════════════════════════════════════════════════════════════════
#  STEP 2 — Patch gradio_client JSON-schema bool crash (Gradio 5.x)
# ══════════════════════════════════════════════════════════════════════
# gr.File emits a FileData schema with `additionalProperties: true` (bool).
# gradio_client's get_type() does `"const" in schema` on that bool → crash.
# Refs: gradio-app/gradio#11722, #10798
import gradio_client.utils as _gc_utils

_orig_get_type = _gc_utils.get_type


def _safe_get_type(schema):
    if isinstance(schema, bool):
        return "boolean"
    return _orig_get_type(schema)


_gc_utils.get_type = _safe_get_type

_orig_json_schema_to_python_type = _gc_utils._json_schema_to_python_type


def _safe_json_schema_to_python_type(schema, defs=None):
    if not isinstance(schema, dict):
        return "Any"
    return _orig_json_schema_to_python_type(schema, defs)


_gc_utils._json_schema_to_python_type = _safe_json_schema_to_python_type

# ══════════════════════════════════════════════════════════════════════
#  STEP 3 — Imports (spaces MUST come after login())
# ══════════════════════════════════════════════════════════════════════
import spaces
import gradio as gr
import uvicorn

os.environ["GRADIO_SERVER_PORT"] = "7860"
os.environ["GRADIO_SERVER_NAME"] = "0.0.0.0"

from app import state
from app.main import app as fastapi_app
from src.rag.guardrails import check_and_sanitize_input

HF_PORT = 7860


def _format_citations(cites):
    return "\n".join(
        f"- **[{c['index']}]** `{c['chunk_id']}` (section: {c.get('section_title')}, p.{c.get('page_start')})"
        for c in cites
    ) or "_None_"


@spaces.GPU(duration=15)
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


@spaces.GPU(duration=45)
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


@spaces.GPU(duration=15)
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


@spaces.GPU(duration=5)
def classify_text(text):
    if state.classifier is None:
        return "Initializing, retry in a moment."
    pred = state.classifier.classifier.predict(text, is_normalized=False)
    return json.dumps(pred, indent=2)


@spaces.GPU(duration=30)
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
        o1 = gr.Markdown()
        b1.click(fn=simple_qa, inputs=[q1, c1, k1], outputs=o1)

    with gr.Tab("Multi-step Research (Agent A)"):
        with gr.Row():
            q2 = gr.Textbox(label="Complex question", scale=4)
            c2 = gr.Dropdown(["reference", "production"], value="reference", label="Corpus", scale=1)
            k2 = gr.Slider(1, 10, value=5, step=1, label="Top-K", scale=1)
        b2 = gr.Button("Run agent", variant="primary")
        o2 = gr.Markdown()
        b2.click(fn=ask_docintel, inputs=[q2, c2, k2], outputs=o2)

    with gr.Tab("Search (chunks only)"):
        with gr.Row():
            q3 = gr.Textbox(label="Query", scale=4)
            c3 = gr.Dropdown(["reference", "production"], value="reference", label="Corpus", scale=1)
            k3 = gr.Slider(1, 10, value=5, step=1, label="Top-K", scale=1)
        b3 = gr.Button("Search")
        o3 = gr.Markdown()
        b3.click(fn=search_docs, inputs=[q3, c3, k3], outputs=o3)

    with gr.Tab("Classify"):
        t4 = gr.Textbox(label="Text to classify", lines=4)
        b4 = gr.Button("Classify")
        o4 = gr.Code(label="Result", language="json")
        b4.click(fn=classify_text, inputs=t4, outputs=o4)

    with gr.Tab("Ingest"):
        f5 = gr.File(label="Upload document", type="filepath")
        b5 = gr.Button("Ingest")
        o5 = gr.Code(label="Result", language="json")
        b5.click(fn=ingest_file, inputs=f5, outputs=o5)


from fastapi.responses import RedirectResponse


@fastapi_app.get("/")
def root():
    return RedirectResponse(url="/gradio")


app = gr.mount_gradio_app(fastapi_app, demo, path="/gradio")


if __name__ == "__main__":
    print("PORT env:", os.environ.get("PORT"))
    print("GRADIO_SERVER_PORT env:", os.environ.get("GRADIO_SERVER_PORT"))
    print("HF_TOKEN present:", bool(os.getenv("HF_TOKEN")))
    state.init()
    uvicorn.run(app, host="0.0.0.0", port=HF_PORT)