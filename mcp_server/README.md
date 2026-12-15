# Doc Intel — MCP Server

Exposes the Doc Intel API as **Model Context Protocol (MCP)** tools, usable from any MCP-compatible client (Claude Desktop, Cursor, custom agents).

## Tools

| Tool | Input | Returns |
|------|-------|---------|
| `classify_document` | `text: str` | `{category, confidence, auto_route, probabilities}` |
| `search_documents` | `query, corpus, top_k` | `[{chunk_id, doc_id, content, score, chunk_type, section_title}]` |
| `answer_question` | `query, corpus, top_k` | `{answer, citations, abstained}` |
| `ingest_document` | `file_path: str` (must be in `data/uploads/`) | `{doc_id, status, category, confidence, searchable}` |

`corpus` is either `reference` (812 benchmark docs) or `production` (uploads).

## Known limitations 

**Use `sys.executable`**: the MCP client must spawn the server with the same Python interpreter as the project venv. Using `"python"` on PATH may launch the system Python, which lacks the project dependencies and fails to load the retriever (classifier still works because ONNX is local, but `search_documents` and `answer_question` return `'NoneType' object has no attribute 'retrieve'`).

## Requirements

```bash
pip install "mcp>=2"
```
