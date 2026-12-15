import os
import spaces
import gradio as gr
import uvicorn

os.environ["GRADIO_SERVER_PORT"] = "7860"
os.environ["GRADIO_SERVER_NAME"] = "0.0.0.0"

from app import state
from app.main import app as fastapi_app
from src.rag.guardrails import check_and_sanitize_input

HF_PORT = 7860


@spaces.GPU
def ask_docintel(query: str, corpus: str, top_k: int) -> str:
    """Gradio event handler — decorated with @spaces.GPU so ZeroGPU
    detects a GPU-bound function at startup."""
    if state.research_agent is None:
        return "System is initializing models (~25s on cold start), please retry in a moment."
    check = check_and_sanitize_input(query)
    if not check.allowed:
        return f"Blocked by security policy: {check.reason}"
    res = state.research_agent.run(check.sanitized_query, corpus=corpus, top_k=int(top_k))
    cites = "\n".join(
        f"- **[{c['index']}]** `{c['chunk_id']}` (section: {c.get('section_title')}, p.{c.get('page_start')})"
        for c in res.get("citations", [])
    )
    return (
        f"### Answer\n{res['answer']}\n\n"
        f"**Sub-queries:** `{res['sub_queries']}` | **Max Reranker Score:** `{res['max_score']}` | **Abstained:** `{res['abstained']}`\n\n"
        f"### Citations\n{cites or '_None_'}"
    )


with gr.Blocks(title="DocIntel — Agentic RAG & IDP") as demo:
    gr.Markdown("# 📄 DocIntel — Agentic RAG & Intelligent Document Processing")
    gr.Markdown("Full REST API & interactive Swagger documentation available at **`/api/docs`**.")
    with gr.Row():
        q_in = gr.Textbox(label="Question", placeholder="Ask a question across the indexed corpus...", scale=4)
        corpus_in = gr.Dropdown(["reference", "production"], value="reference", label="Corpus", scale=1)
        topk_in = gr.Slider(1, 10, value=5, step=1, label="Top-K", scale=1)
    btn = gr.Button("Run Multi-Step Research Agent", variant="primary")
    out = gr.Markdown()
    btn.click(fn=ask_docintel, inputs=[q_in, corpus_in, topk_in], outputs=out)

from fastapi.responses import RedirectResponse

@fastapi_app.get("/")
def root():
    return RedirectResponse(url="/gradio")

app = gr.mount_gradio_app(fastapi_app, demo, path="/gradio")


if __name__ == "__main__":
    print("PORT env:", os.environ.get("PORT"))
    print("GRADIO_SERVER_PORT env:", os.environ.get("GRADIO_SERVER_PORT"))
    print(f"Binding uvicorn on 0.0.0.0:{HF_PORT}")

    state.init()
    uvicorn.run(app, host="0.0.0.0", port=HF_PORT)