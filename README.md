---
title: Doc Intel
emoji: 🌍
colorFrom: red
colorTo: green
sdk: gradio
sdk_version: 5.9.1
python_version: '3.11'
app_file: hf_app.py
pinned: false
license: mit
short_description: document intelligence platform
---



# DocIntel — Enterprise Agentic RAG & Document Intelligence Platform

[![Python 3.11+](https://shields.io)](https://python.org)
[![FastAPI](https://shields.io)](https://tiangolo.com)
[![LangGraph](https://shields.io)](https://github.io)
[![ONNX Runtime](https://shields.io)](https://onnxruntime.ai)
[![MCP v2](https://shields.io)](https://modelcontextprotocol.io)
[![DeepEval](https://shields.io)](https://deepeval.com)

**DocIntel** is an end-to-end **Document Intelligence & Agentic RAG** system built for enterprise document workflows. It automates multi-format document ingestion, temperature-calibrated ONNX classification with Human-in-the-Loop (HITL) routing, hybrid retrieval with cross-encoder reranking, multi-step LangGraph agents, deterministic LLM guardrails, and standardized tool exposure via **FastAPI** and **Model Context Protocol (MCP v2)**.

---

## Key Highlights & Results

| Pipeline Stage | Key Metric | Engineering Impact |
| :--- | :--- | :--- |
| **1. Multi-Format Parsing & OCR** | **17.35% CER** (`CORD`) / **0.54 F1** (`FUNSD`) | Unified extraction across **5 formats** (PDF, DOCX/XML, XLSX, RFC-5322 emails, scans) via `PyMuPDF` & `RapidOCR`, normalized into **Neon PostgreSQL**. |
| **2. ONNX Classification & HITL** | **88.31% F1 Macro** (`0.0558 ECE`, `15.2 ms`) | Calibrated `DistilBERT` ONNX auto-routes **87.9%** of docs at **95.1% accuracy**; escalates **12.1%** uncertain cases to LangGraph `interrupt()` HITL (**100% routing accuracy**). |
| **3. Hybrid Retrieval & Rerank** | **91.18% Hit@5** / **89.71% Recall@5** | `Dense (pgvector HNSW) + BM25` RRF fused with `bge-reranker-base` (**+29.4% Recall@5** over Dense alone; **100%** on Excel/JSON). |
| **4. Grounded RAG & Guardrails** | **90.0% Faithfulness** / **100% Abstention** | `gpt-oss-20b` hardened by **6 deterministic guardrails** (injection block, PII redaction, **100% numeric/date fact-check**), evaluated via DeepEval (`Gemini` judge). |
| **5. Multi-Hop Research Agent** | **95.0% Multi-Hop Faithfulness** | LangGraph query-decomposer achieving **100% decomposition accuracy** (`1–3` sub-queries) with a `0.35` score gate and `recursion_limit=10`. |
| **6. API, Security & MCP v2** | **8 Endpoints** + **4 MCP Tools** | Production **FastAPI** (`X-API-Key` RBAC, `slowapi` rate limits, Prometheus `/metrics`) + **MCP v2** `stdio` server for Claude Desktop / Cursor. |



## Architecture Overview

```mermaid
flowchart TD
    subgraph Ingestion["1. Document Ingestion & HITL Routing"]
        F[Raw File: PDF / DOCX / XLSX / Image] --> R[Multi-Format Parser Router]
        R --> N[Text Normalizer]
        N --> DB[(Neon PostgreSQL: ingested_documents)]
        N --> ONNX[Calibrated ONNX Classifier]
        ONNX -->|confidence >= 0.80| IDX[Chunker + Embeddings -> pgvector & BM25]
        ONNX -->|confidence < 0.80| HITL[LangGraph interrupt: Human Review]
        HITL -->|Approve / Correct| IDX
        HITL -->|Reject| REJ[(status = 'rejected')]
    end

    subgraph RAG["2. Hybrid Retrieval & Grounded Generation"]
        Q[User Query] --> IG[Input Guardrails: Injection & PII Redaction]
        IG --> PLAN[LangGraph Query Decomposer: 1-3 Sub-Queries]
        PLAN --> RET[Hybrid Retriever: Dense pgvector + BM25 + RRF]
        RET --> RNK[Cross-Encoder Reranker]
        RNK -->|max_score < 0.35| ABS[Abstention Gate]
        RNK -->|max_score >= 0.35| LLM[Groq: openai/gpt-oss-20b]
        LLM --> OG[Output Guardrails: Citation & Leakage Check]
        OG --> ANS[Cited Answer + LangSmith Trace]
    end

    subgraph Interfaces["3. External Interfaces"]
        API[FastAPI REST API: RBAC + Rate Limit + /metrics]
        MCP[MCP v2 Server: stdio tools for Claude / Cursor]
    end

    Interfaces --> Ingestion
    Interfaces --> RAG
```

---

## Key Features

## 1. Multi-Format Ingestion, Parsing & Normalization

DocIntel ingests heterogeneous enterprise documents through a dedicated deterministic pipeline (`src/parsing/`, `src/preprocessing/`, `src/ingestion/ingestor.py`) before any ML inference occurs:

### A. Format-Specific Parser Routing (`DocumentRouter`)
Each incoming file is automatically routed to a specialized extractor based on its format and internal structure:

| Format | Extensions | Library / Engine | Extracted Structure |
| :--- | :--- | :--- | :--- |
| **Native & Scanned PDFs** | `.pdf` | `PyMuPDF` (`fitz`) + `Pillow` + `RapidOCR` | Extracts native text and layout per page, automatically rendering pages to images (`PIL.Image`) for **RapidOCR** fallback when scanned content is detected. |
| **Excel Workbooks** | `.xlsx`, `.xls` | `openpyxl` | Multi-sheet parser preserving sheet titles, column headers, and row-level context blocks (`table_row` / `table_sub`). |
| **Emails (RFC-5322)** | `.eml` | `email.parser.Parser` (`email.policy`) | Extracts structured headers (`From`, `To`, `Subject`, `Date`), decodes MIME multipart bodies, and captures attachment metadata. |
| **Structured Config / XML** | `.xml` | `xml.etree.ElementTree` | Parses hierarchical XML tags, attributes, and configuration key-value structures into clean text sections. |
| **Scanned Images** | `.png`, `.jpg`, `.jpeg`, `.tiff` | `rapidocr_onnxruntime` + `Pillow` | ONNX-accelerated Optical Character Recognition converting raw document scans into text blocks. |

### B. OCR Quality Benchmark (`RapidOCR` on FUNSD & CORD)
Before training downstream models, OCR extraction fidelity was quantitatively evaluated across **343 real-world scanned documents** (`FUNSD` forms and `CORD` receipts) using **Character Error Rate (CER)**, **Word Error Rate (WER)**, and token-level **F1**:

| Benchmark Dataset | Docs (`n`) | Precision | Recall | F1 Score | CER ↓ | WER ↓ | Length Ratio |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **CORD (Receipts)** | 194 | 0.7788 | 0.6830 | **0.7242** | **0.1735** | **0.3966** | 0.97 |
| **FUNSD (Forms)** | 149 | 0.6611 | 0.4650 | **0.5418** | **0.4722** | **0.7343** | 0.93 |

* **Key Engineering Takeaway:** While `RapidOCR` achieves strong character fidelity on structured receipts (**CER = 17.35%**), multi-column noisy forms (`FUNSD`) exhibit higher word-order dispersion (**WER = 73.43%**). This directly motivated: (1) an aggressive **Text Normalization** stage, (2) **Hybrid Retrieval (Dense + BM25)** to tolerate OCR typos, and (3) **confidence-calibrated HITL gating** (`< 0.80`) on low-quality scans.

### C. Text Normalization (`TextNormalizer`)
Once raw text (`raw_text`) is extracted, a dedicated normalization stage produces `clean_text`:
* Strips OCR noise, broken line wraps, control characters, and redundant whitespace while preserving domain-critical tokens (currency figures, dates, invoice IDs, and table delimiters).
* Enforces strict **training-serving parity** by applying the exact same normalization logic during offline dataset preparation and online inference.

### D. Relational Persistence in Neon PostgreSQL (`ingested_documents`)
`DocumentIngestor` persists every parsed document idempotently (`ON CONFLICT (doc_id) DO UPDATE`) into the **`ingested_documents`** table in **Neon PostgreSQL**:
* Stores `doc_id`, `source_dataset`, `sub_category`, `file_name`, `file_format`, `parse_method`, `raw_text`, `clean_text`, `doc_metadata` (`JSONB`), and `sections` (`JSONB`).
* Sets the initial lifecycle state to `status = 'parsed'`, ready for downstream ONNX classification.

---

## 2. Knowledge Distillation, Calibrated Classification & HITL Routing

Incoming documents must be routed across **4 enterprise categories** (`financial`, `administrative`, `operational`, `knowledge_reference`). Naive keyword/lexicon rules suffered from heavy semantic overlap across multi-source documents, motivating a principled supervised ML pipeline (`src/inference/`).

### A. Weak Supervision via LLM Knowledge Distillation
* **Teacher Model (`Qwen/Qwen2.5-7B-Instruct`):** Generated semantic pseudo-labels from normalized document text (`clean_text`), replacing brittle rule-based heuristics.
* **Zero-Leakage Group Splitting (`StratifiedGroupKFold`):** Near-duplicate documents (cosine similarity `> 0.85`, e.g., email threads or near-identical receipts) were clustered into shared `group_id`s before splitting into **Train (580 docs) / Validation (116 docs) / Held-Out Test (116 docs)**, guaranteeing zero data leakage across splits while preserving class balance.

### B. Multi-Paradigm Model Benchmark (Held-Out Test Set — 116 Docs)
Five architectures spanning lexical baselines, frozen dense embeddings, fine-tuned transformers (`DistilBERT` & `RoBERTa` with Head+Tail `384+128` truncation), and a 4-model Soft-Voting Ensemble were benchmarked:

| Model Paradigm | Test Macro-F1 | Test Weighted-F1 | Test Accuracy | Latency (ms/doc) | Production Decision |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **1. TF-IDF + Logistic Regression** *(Lexical Baseline)* | 0.7834 | 0.7821 | 0.7845 | 0.571 | Rejected (underfits semantic nuance) |
| **2. BGE-small + Logistic Regression** *(Frozen Embeddings)* | 0.8351 | 0.8378 | 0.8362 | 8.499 | Rejected (lower recall on operational/ref) |
| **3. RoBERTa-base** *(Fine-Tuned, Head+Tail 384+128)* | **0.8858** | 0.8893 | **0.8879** | 28.942 | Rejected (2× slower than DistilBERT) |
| **4. DistilBERT-base *(Fine-Tuned)* + Label Smoothing (`0.1`)** | **0.8831** | **0.8884** | **0.8879** | **15.203** | **Selected & Exported to ONNX (`ORT_ENABLE_ALL`)** |
| **5. Soft-Voting Ensemble** *(4 Models)* | 0.8839 | **0.8897** | **0.8879** | 53.215 | Rejected (3.5× latency for +0.08% Macro-F1) |

* **Why DistilBERT + Label Smoothing (`0.1`) won:** Matches the Soft-Voting Ensemble's **88.79% Test Accuracy** and **0.8831 Macro-F1** at **3.5× lower inference latency** (`15.2 ms/doc`), making single-model ONNX deployment optimal.

### C. Post-Hoc Probability Calibration & Selective HITL Policy
Using a scalar temperature ($T = 0.639$) and confidence threshold ($\tau = 0.80$) **strictly frozen on the validation set**, we evaluated probability calibration (**Expected Calibration Error — ECE**) and selective automation on the held-out test set:

| Calibrated Model ($T = 0.639$) | Test ECE ↓ | Test Log-Loss ↓ | Auto-Routed ($\ge 0.80$) | Auto-Routed Accuracy | Escalated to HITL (`requires_review`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **DistilBERT-LS (ONNX Production)** | **0.0558** | 0.3345 | **87.9% (102/116)** | **95.1%** | **12.1% (14/116)** |
| **Soft-Voting Ensemble (4 Models)** | 0.0677 | **0.2971** | 81.0% (94/116) | 96.8% | 19.0% (22/116) |

* **Operational Impact:** The calibrated `DistilBERT` ONNX model achieves an **ECE of 0.0558** (well-calibrated probabilities), automating **87.9%** of incoming documents at **95.1% accuracy** while escalating the remaining **12.1%** ambiguous cases to a human reviewer via LangGraph `interrupt()`.

---

## 3. Structure-Aware Chunking & pgvector HNSW Indexing

### A. Relational & Vector Database Architecture (Neon PostgreSQL)
To isolate evaluation benchmarks from live production uploads without data contamination, storage is organized around a strict relational schema in **Neon PostgreSQL** with **`pgvector`**:
* **`ingested_documents`:** Tracks newly uploaded production documents (`doc_id`, `category`, `confidence`, `auto_route`, `status` lifecycle, `clean_text`, `JSONB` metadata), linked to the reference corpus schema.
* **`document_chunks`:** Stores all vectorized chunks across `reference` and `production` corpora (`ON DELETE CASCADE` on parent documents), indexed with an **HNSW (Hierarchical Navigable Small World)** vector index on `BAAI/bge-small-en-v1.5` (`384`-dim) embeddings for sub-linear approximate nearest-neighbor search.

### B. Structure-Aware Document Chunking (`src/rag/chunker.py`)
Naive fixed-size splitting destroys tabular relationships and strips section context. `DocumentChunker` applies a **content-type-adaptive chunking strategy** with strict token-window enforcement (`max_content_tokens = 500`, safely below the `512`-token limit of `BAAI/bge-small-en-v1.5`):

| Section Type | Strategy & Chunk Types Emitted | Context Preservation Mechanism |
| :--- | :--- | :--- |
| **Narrative / Email / OCR** | Recursive character splitting (`chunk_size = 1200`, `overlap = 150`, separators `["\n\n", "\n", ". ", " "]`) → `narrative` / `ocr` | Prefixes every split with `Section: <title> (p. <start>-<end>)` so isolated chunks retain citation provenance. |
| **Short Tables (`≤ 15` rows)** | Emits **1** `table_global` overview (`is_context_only: True`) + **N** atomic `table_row` chunks (`1` row per chunk) | Every `table_row` chunk repeats `Table: <title>` and `Columns: <headers>` above `Row: <values>`, enabling exact row-level retrieval. |
| **Long Tables (`> 15` rows)** | Emits **1** `table_global` overview + batched `table_sub` chunks (`rows_per_subtable = 8`) | Each sub-table repeats the table title, row range `(rows start-end)`, and full column headers so no row loses its schema. |

* **Deterministic Chunk IDs & Rich Metadata:** Every chunk receives a deterministic identifier (`{corpus}_{doc_id}_s{section_idx:02d}_{suffix}`), exact `chunk_token_count`, page span (`page_start`, `page_end`), and flattened `JSONB` metadata (`category`, `file_format`, `row_index`, `is_context_only`).

### C. Atomic Vector Indexing (`src/rag/indexer.py`)
`VectorIndexer` orchestrates batch embedding and transactional persistence into Neon `pgvector`:
* **Noise Filtering:** Drops micro-chunks below `min_chunk_tokens = 20` (e.g., stray OCR headers or empty cells) and re-indexes remaining chunks sequentially.
* **L2-Normalized Dense Embeddings:** Encodes chunks in batches (`batch_size = 32`) using `BAAI/bge-small-en-v1.5` (`normalize_embeddings=True`) for fast cosine similarity search via Neon's **HNSW** index.
* **Atomic Idempotent Upserts:** Executes `DELETE` of stale chunks, batched `INSERT` (`step = 100`), and `status = 'indexed'` updates inside a single ACID transaction (`engine.begin()`), isolating `ref_doc_id` (`reference` corpus) from `ingested_doc_id` (`production` corpus).

---

## 4. Multi-Stage Hybrid Retrieval & Cross-Encoder Reranking

To handle both exact identifier lookups (invoice IDs, commands, table keys) and semantic multi-document reasoning, DocIntel implements a two-stage retrieval funnel (`src/rag/retrievers/`):

1. **Candidate Generation (`pool = 30`):** Runs **Dense Retrieval** (`BAAI/bge-small-en-v1.5` cosine similarity on Neon `pgvector` HNSW) and **Lexical Retrieval** (`BM25Okapi` with IDF weighting, excluding `table_global` overview chunks) in parallel, fusing the top-30 candidates via **Reciprocal Rank Fusion** ($k = 60$).
2. **Cross-Encoder Reranking (`top_k = 5`):** Scores all 30 `(query, chunk)` pairs jointly with **`BAAI/bge-reranker-base`** to select the final top-5 context chunks.

### Retrieval Benchmark Across 4 Architectures (`top_k = 5`)

| Retriever Architecture | Hit@5 ↑ | Recall@5 ↑ | MRR@5 ↑ | Pos Top-1 Score | Neg Top-1 Score | Latency (CPU) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Dense (`pgvector` HNSW)** | 64.71% | 60.29% | 0.5672 | 0.7236 | 0.6436 | 190.2 ms |
| **2. Lexical (`BM25Okapi`)** | 85.29% | 82.35% | 0.7794 | 35.63 | 18.86 | 32.5 ms |
| **3. Hybrid (`Dense + BM25 RRF`, $k=60$)** | 82.35% | 80.15% | 0.6897 | 0.0307 | 0.0317 | 167.2 ms |
| **4. Hybrid RRF + Cross-Encoder Reranker** | **91.18%** | **89.71%** | **0.8172** | **0.7084** | **0.1994** | 20.8 s |

### Breakdown by Document Format & Query Type (`Recall@5`)
* **Format-level gains (`Hybrid + Reranker`):** Reaches **100.0%** on Excel (`xlsx`) and `json`, **87.5%** on `email` and scanned images (`png`), and **78.57%** on `pdf` (up from `33.33%` on JSON and `62.5%` on Excel with pure Dense search).
* **Query-type complementarity:** Pure `BM25` excels on exact `factual_lookup` (**87.5%**) but drops to **50.0%** on `comparison`, whereas `Hybrid RRF + Reranker` achieves **100.0%** on `aggregation`, **90.0%** on `comparison`, and **87.5%** on both `factual_lookup` and `narrative`.
* **Calibrated Abstention Threshold (`0.35`):** Cross-Encoder reranking creates a wide margin between positive queries (`mean top-1 = 0.7084`) and out-of-domain queries (`mean top-1 = 0.1994`), directly motivating the `min_rerank_score = 0.35` pre-LLM abstention gate.

--- 

## 5. Grounded Generation, Deterministic Guardrails & DeepEval

### A. Grounded Answer Generation (`src/rag/generator.py`)
* **Generator LLM:** `openai/gpt-oss-20b` served via **Groq** (`temperature = 0.0`, `max_tokens = 1500`) for deterministic, low-latency synthesis.
* **Strict Inline Citation Parsing:** Prompts the model to cite retrieved passages using `[1]`, `[2]` tags, maps valid tags back to exact `chunk_id`, `section_title`, and `page_start`/`page_end` metadata, and strips out-of-range tags.
* **End-to-End Observability:** Every generation run is traced with `@traceable` in **LangSmith**, capturing retrieved chunks, token usage, latency, and guardrail triggers.

### B. 6-Layer Deterministic Security & Hallucination Guardrails (`src/rag/guardrails.py`)
Rather than relying on a slow secondary LLM judge at runtime, DocIntel enforces **6 sub-2ms deterministic guardrails** across input, context, and output:

1. **Direct Prompt Injection & Jailbreak Filter (`Input`):** Regex rules block instruction-override attempts (*"ignore previous instructions"*, *"reveal system prompt"*, *"developer mode"*, `<|im_start|>`) prior to retrieval.
2. **Input PII & Secret Redaction (`Input`):** Masks SSNs, credit card numbers, API keys (`sk-`, `gsk_`, `AIza`, `lsv2_`), emails, and phone numbers before queries reach external LLM or tracing APIs.
3. **Indirect Prompt Injection Sanitization (`Context`):** Strips control tokens (`<|system|>`, `<|assistant|>`, `<|im_start|>`) from ingested document chunks and isolates context inside `<untrusted_context>` boundaries.
4. **System Prompt Leakage Prevention (`Output`):** Blocks responses echoing internal prompt directives and forces safe abstention.
5. **Strict Citation Enforcement (`Output`):** Any affirmative answer containing zero valid `[N]` citations is automatically overridden with `"Information not found in the provided documents."`
6. **Numeric & Date Fact-Checking + Output PII Masking (`Output`):** Extracts every number and date (`YYYY-MM-DD`, `DD/MM/YYYY`) from the generated answer (excluding `[N]` citation tags) and verifies that **100% of them appear verbatim in the cited chunks**—blocking subtle numeric hallucinations—before applying a final PII redaction pass on the output.

### C. DeepEval Benchmark (40 Queries — Independent `Gemini-3.5-Flash-Lite` Judge)
Evaluated on **35 positive queries** (narrative, tabular, multi-fact) and **5 out-of-domain negative queries** using **DeepEval** with an independent **Gemini (`gemini-3.5-flash-lite`)** judge:

| Metric | Score | Scope & Interpretation |
| :--- | :---: | :--- |
| **Mean Faithfulness** | **90.0%** | Claims strictly entailed by the top-5 retrieved chunks (zero fabrication) |
| **Mean Answer Relevancy** | **93.8%** | Direct, focused answers matching user query intent |
| **Inline Citation Accuracy** | **85.7%** | Affirmative answers containing valid `[N]` tags mapped to source chunks |
| **Out-of-Domain Abstention** | **100.0% (5/5)** | Unanswerable queries cleanly refused via reranker score gate + guardrails |

--- 

## 6. Agentic Workflows & Human-in-the-Loop (LangGraph)

Beyond single-pass RAG, DocIntel orchestrates two stateful, bounded **LangGraph** state machines (`src/agents/`) traced end-to-end in **LangSmith** (`@traceable`) with strict loop-prevention guarantees (`MAX_SUB_QUERIES = 3`, `recursion_limit = 10`).

---

### A. Agent 1 — `MultiStepResearchAgent` (`src/agents/research_agent.py`)
Built for comparative and multi-hop queries where a single retrieval query misses facts spread across distinct documents.

#### State Schema (`ResearchAgentState`)
Tracks `query`, `corpus`, `top_k`, `min_score` (`0.35`), `sub_queries`, deduplicated `chunks`, `max_score`, `answer`, `citations`, `abstained`, and an execution audit trail `steps`.

#### Graph Topology & Node Execution
```mermaid
flowchart LR
    S((START)) --> D[Node 1: decompose]
    D --> R[Node 2: retrieve]
    R --> G{Conditional Edge:\nmax_score >= 0.35?}
    G -->|Yes| GEN[Node 3a: generate]
    G -->|No| ABS[Node 3b: abstain]
    GEN --> E((END))
    ABS --> E
```

1. **Node 1 — `decompose` (`_decompose_node`):** Invokes `ChatGroq` (`openai/gpt-oss-20b`, `temperature = 0.0`) with `.with_structured_output(QueryPlan)` to split complex questions into **1 to 3 case-insensitively deduplicated sub-queries** (keeping 1 query for simple facts, and safely falling back to `[query]` if structured parsing fails).
2. **Node 2 — `retrieve` (`_retrieve_node`):** Runs `HybridRerankRetriever` sequentially across each sub-query, merges results into `best_by_id` (retaining each `chunk_id`'s highest Cross-Encoder score), sorts descending, and keeps the top `top_k = 5` chunks alongside `max_score`.
3. **Conditional Edge — `_route_by_score`:** Gates generation on `bool(chunks) and max_score >= min_score` (`0.35`).
4. **Node 3a — `generate` (`_generate_node`):** Sanitizes chunk contents via `sanitize_chunk_text()`, prompts `gpt-oss-20b` (`max_tokens = 1500`) for inline `[N]` citations, parses valid tags (`[1]`, `【1】`), and runs `enforce_output_guardrails()` (leakage check, zero-citation override, numeric/date fact-checking against cited chunks, and output PII redaction).
5. **Node 3b — `abstain` (`_abstain_node`):** Short-circuits LLM generation when `max_score < 0.35`, returning `"Information not found in the provided documents."` with `abstained = True` and zero wasted LLM tokens.

---

### B. Agent 2 — `DocumentRoutingAgent` (`src/agents/routing_agent.py`)
Formalizes document ingestion, calibrated classification, and Human-in-the-Loop (HITL) supervision into a persistent, resumable LangGraph workflow backed by a checkpointer (`MemorySaver` / PostgreSQL thread state).

#### State Schema (`RoutingAgentState`)
Tracks `file_path`, `doc_id`, `file_name`, `text_preview` (`clean_text[:600]`), `category`, `confidence`, `auto_route`, `probabilities`, lifecycle `status`, `human_decision`, and `steps`.

#### Graph Topology & HITL Lifecycle
```mermaid
flowchart LR
    S((START)) --> ING[Node 1: ingest]
    ING --> CLF[Node 2: classify]
    CLF --> CG{Conditional Edge:\nauto_route >= 0.80?}
    CG -->|Yes| IDX[Node 3b: index]
    CG -->|No| HITL[Node 3a: human_review\nLangGraph interrupt]
    HITL --> PG{Conditional Edge:\nhuman action?}
    PG -->|approve / correct| IDX
    PG -->|reject| E((END))
    IDX --> E
```

1. **Node 1 — `ingest` (`_ingest_node`):** Routes and normalizes the raw file via `DocumentIngestor.ingest_file()`, persists it in Neon `ingested_documents` (`status = 'parsed'`), and loads `text_preview` (`600` chars) for potential human inspection.
2. **Node 2 — `classify` (`_classify_node`):** Runs `DocumentClassificationService.classify_documents([doc_id])` using the temperature-calibrated ONNX model ($T = 0.639$), updating Neon to `'classified'` (`confidence >= 0.80`) or `'requires_review'` (`confidence < 0.80`).
3. **Conditional Edge — `_route_by_confidence`:** Routes high-confidence documents directly to `index` and pauses low-confidence documents at `human_review`.
4. **Node 3a — `human_review` (`_human_review_node`):** Calls LangGraph **`interrupt()`**, suspending execution and exposing `{doc_id, file_name, predicted_category, confidence, probabilities, text_preview, allowed_actions}` under `thread_id`. When resumed via `Command(resume={"action": ..., "category": ...})`:
   * **`approve`:** Promotes `status = 'classified'` and `auto_route = True`, then routes to `index`.
   * **`correct`:** Updates `category` in Neon to the reviewer's label, sets `status = 'classified'`, and routes to `index`.
   * **`reject`:** Marks `status = 'rejected'` (`auto_route = False`) and routes directly to `END` without ever indexing the document.
5. **Node 3b — `index` (`_index_node`):** Transitions Neon status through `'chunked'` → `VectorIndexer.index_corpus(corpus="production")` → `'indexed'` (automatically rolling back to `'failed'` on exception). Pending reviews can be queried anytime via `list_pending_reviews()`.

---

### C. Agent Trajectory & HITL Evaluation (`src/agents/evaluate_agents.py`)
Two LangGraph agents are evaluated end-to-end: **DocumentRoutingAgent**
(Agent B — confidence-gated ingestion with HITL) and
**MultiStepResearchAgent** (Agent A — query decomposition, multi-retrieval,
score-gated generation).

All evaluation code lives in `scripts/evaluate_agents.py` and produces a JSON
report in `data/eval/agent_eval_results.json`. Trajectory metrics are
deterministic (parsed from the agent's `steps` field, zero LLM cost). Only
Faithfulness uses an LLM judge (Gemini Flash Lite, throttled and cached).

#### Agent B — DocumentRoutingAgent

Four deterministic scenarios with mocked ingestor, classifier and indexer
(no DB writes, no LLM calls). Each scenario verifies both the final status
and the exact LangGraph node sequence executed.

| Metric | Value | What it measures |
|---|---:|---|
| **HITL & routing accuracy** | **1.00** (4/4) | Auto-route at conf ≥ 0.80 → `indexed`; HITL `approve` → `indexed`; HITL `correct` → category replaced then `indexed`; HITL `reject` → `rejected`, never indexed |
| **Step order accuracy** | **1.00** | Exact node sequence: `[ingest, classify, index]` (auto-route), `[ingest, classify, human_review, index]` (approve/correct), `[ingest, classify, human_review]` (reject) |


#### Agent A — MultiStepResearchAgent

Eight annotated queries: 3 simple, 3 multi-hop, 2 out-of-domain negatives.
Metrics are grouped by dimension.

**Trajectory (LangGraph node sequence)**

| Metric | Value | What it measures |
|---|---:|---|
| **Step order accuracy** | **1.00** | `steps[0]` = `decompose`, `steps[1]` = `retrieve` on every query |
| **Terminal step accuracy** | **1.00** | Final node matches the outcome: `generate` when the LLM answered, `abstain` (score gate) or `generate` with forced abstention (guardrail) otherwise |
| **Gate correctness (low score)** | **1.00** | Zero tolerance: every query with `max_score < 0.35` abstained before calling the LLM |
| **Decomposition heuristic pass rate** | **1.00** | Simple → 1 sub-query, multi-hop → 2–3 sub-queries |
| **Echo sub-query rate** | 0.25 | Share of sub-queries identical to the original query (expected: simple + negative queries are not decomposed) |
| **Mean retriever calls / query** | 1.25 | Sub-queries per query — efficiency proxy |
| **Mean latency** | 41,468 ms | Dominated by the CPU cross-encoder reranker (~10–15 s per sub-query) |

**Behaviour**

| Metric | Value | What it measures |
|---|---:|---|
| **Positive citation accuracy** | 0.67 (4/6) | Positive queries with a non-abstained answer **and** at least one citation. The 2 misses are P&L-table queries where the LLM produced no inline citation — the guardrail forced abstention |
| **Negative abstention accuracy** | **1.00** (2/2) | Out-of-domain queries abstained before generating (score gate or guardrail) |

**Grounding & correctness**

| Metric | Value | What it measures |
|---|---:|---|
| **Citation grounding accuracy** | **1.00** (4/4) | Deterministic: every number/date in the answer appears in at least one cited chunk (`_extract_verifiable_tokens`) |
| **End-to-end correctness** | **1.00** (4/4) | All expected keywords appear in the answer, on the 4 annotated queries (`ag_01`, `ag_02`, `ag_04`, `ag_06`) |

**Faithfulness (LLM judge)**

| Metric | Value | What it measures |
|---|---:|---|
| **Mean faithfulness** | **1.00** (4/4) | DeepEval `FaithfulnessMetric` scored by Gemini Flash Lite. Averaged **only on non-abstained responses** — abstention is tracked separately by *Negative abstention accuracy* (1.00) |

> **Note on Faithfulness**: the score excludes abstained responses on purpose.
> A correct abstention is not a faithfulness failure — it is measured by the
> dedicated `negative_abstention_accuracy` metric. Faithfulness therefore
> reflects *“when the agent answers, is the answer grounded in the retrieved
> context?”*, while abstention accuracy reflects *“when the answer is not in
> the corpus, does the agent refuse?”*.

#### Summary

| Agent | Trajectory | Behaviour | Grounding | Correctness | Faithfulness |
|---|---|---|---|---|---|
| **B — Routing** | 1.00 | 1.00 | — | — | — |
| **A — Research** | 1.00 | 0.67 pos / 1.00 neg | 1.00 | 1.00 | 1.00 |

All deterministic metrics (trajectory, grounding, abstention, correctness)
achieve **1.00**. The only gap is *positive citation accuracy* on the two
table-heavy queries, where the 20B LLM omitted inline citations and the
guardrail correctly forced abstention.
---

## 7. Production REST API (FastAPI) & Security

DocIntel exposes **12 REST endpoints** (`app/`) built with FastAPI, strict Pydantic v2 contracts (`app/schemas.py`), and production-grade operational safeguards.

### A. Architecture & Operational Safeguards
* **Zero-Reload Singleton Lifecycle (`app/state.py`):** All heavy resources—Neon DB engine, `DocumentRouter`, calibrated ONNX `DistilBERT` classifier, `HybridRerankRetriever`, `DocumentIngestor`, `VectorIndexer`, and both LangGraph agents (sharing a `MemorySaver` checkpointer for HITL state)—are initialized **once at startup** via FastAPI's `lifespan` hook and monitored via `get_ready_status()`.
* **Strict Pydantic v2 HTTP Contracts (`app/schemas.py`):** Decouples internal domain models from the HTTP surface—stripping heavy fields (`raw_text`, raw `sections`, JSONB blobs), enforcing input bounds (`query` `3–500` chars, `top_k` `1–20`), mirroring PostgreSQL `CHECK` states via `DocumentStatus` (`ingested`, `parsed`, `classified`, `chunked`, `indexed`, `requires_review`, `rejected`, `failed`), and exposing full agent traces (`sub_queries`, `steps`, `chunks_used`, `review_payload`).
* **Fail-Closed API Key Authentication (`app/security.py`):** All business endpoints require a valid `X-API-Key` header verified in constant time (`secrets.compare_digest`) against `API_KEY` (failing closed with `HTTP 500` if unset), while `/health` and `/metrics` remain open for infrastructure probes.
* **Rate Limiting & Uniform Error Handling (`app/main.py`):** Applies `slowapi` rate limiting (`10/min` on compute-heavy LLM/ingestion endpoints, `60/min` default) and normalizes `401`, `404`, `422`, `429`, and `500` errors into a consistent `ErrorResponse(detail, error_code)` schema without leaking internal tracebacks.
* **Prometheus Telemetry (`GET /metrics` via `app/metrics.py`):** Exposes custom operational and ML metrics ready for Prometheus scraping:
  * **HTTP & Latency:** `doc_intel_http_requests_total` (`method`, `endpoint`, `status_code`) and `doc_intel_http_request_duration_seconds` (buckets up to `60s` for CPU reranking).
  * **Ingestion & Classification:** `doc_intel_documents_ingested_total`, `doc_intel_chunks_per_document`, and `doc_intel_classification_duration_seconds`.
  * **RAG & LLM Quality:** `doc_intel_rag_calls_total`, `doc_intel_rag_abstentions_total`, `doc_intel_retrieval_duration_seconds`, and `doc_intel_llm_duration_seconds`.

### B. Complete API Endpoints Reference (12 Endpoints)

| Domain | Method | Endpoint | Auth | Description |
| :--- | :---: | :--- | :---: | :--- |
| **System** | `GET` | `/health` | Public | Live Neon DB check (`SELECT 1`) + readiness status of all 6 core components (`healthy` / `degraded` / `unhealthy`) |
| **System** | `GET` | `/metrics` | Public | Prometheus exposition metrics (request counts, latencies, RAG abstentions) |
| **Documents** | `POST` | `/classify` | `X-API-Key` | Stateless file parse + normalize + ONNX classification preview (`category`, `confidence`, `auto_route`, `parse_method`) |
| **Documents** | `POST` | `/documents` | `X-API-Key` | Asynchronous ingestion (`202 Accepted`): persists to Neon + triggers background classify/chunk/index |
| **Documents** | `GET` | `/documents/{doc_id}` | `X-API-Key` | Polls document lifecycle status (`parsed` → `classified` → `indexed` / `requires_review`) & `n_chunks` |
| **Documents** | `DELETE` | `/documents/{doc_id}` | `X-API-Key` | Deletes document from `ingested_documents` with `ON DELETE CASCADE` on `document_chunks` |
| **RAG** | `POST` | `/search` | `X-API-Key` | Pure two-stage hybrid retrieval (`Dense + BM25 RRF + Cross-Encoder`), returning ranked `ChunkResult`s |
| **RAG** | `POST` | `/answer` | `X-API-Key` | Full grounded RAG pipeline with inline `[N]` citations, score gating (`0.35`), and 6-layer guardrails |
| **Agents** | `POST` | `/agents/research` | `X-API-Key` | Runs `MultiStepResearchAgent` (`sub_queries`, `max_score`, `chunks_used`, `steps`, cited `answer`) |
| **Agents** | `POST` | `/agents/route` | `X-API-Key` | Runs `DocumentRoutingAgent` (auto-indexes if `conf >= 0.80` or pauses via `interrupt()` with `thread_id` & `review_payload`) |
| **Agents** | `POST` | `/agents/resume` | `X-API-Key` | Resumes a paused HITL workflow (`thread_id`) with human decision: `approve`, `correct` (with `category`), or `reject` |
| **Agents** | `GET` | `/agents/pending-reviews` | `X-API-Key` | Lists all documents currently awaiting human review (`status = 'requires_review'`) |

--- 

## 8. Model Context Protocol (MCP v2) Server

To make DocIntel natively discoverable and callable by external AI clients (**Claude Desktop**, **Cursor**, **VS Code Copilot**) without requiring a custom frontend, `mcp_server/` implements a standalone **MCP v2 (`MCPServer`)** server over `stdio` transport:

### A. Architecture & Isolation Safeguards
* **Clean `stdio` JSON-RPC Channel (`mcp_server/server.py`):** Redirects Python `logging`, ML progress bars (`tqdm`), and library diagnostics to `logs/mcp_server.log` while keeping `stdout` strictly reserved for MCP JSON-RPC frames—preventing stream corruption or Windows file-descriptor crashes during `SentenceTransformer` / `CrossEncoder` inference.
* **Lazy Singleton Reuse & Structured Error Handling (`_safe`):** Reuses `app.state` singletons (`_ensure_init()`) so models load once per MCP session, and wraps every tool invocation in structured JSON error payloads rather than crashing the host connection.
* **Path-Sandboxed File Ingestion (`mcp_server/tools.py`):** Enforces strict directory sandboxing (`Path.resolve().relative_to("data/uploads")`) on `ingest_document` to prevent arbitrary file reads or path-traversal attacks.

### B. Exposed MCP Tools (4 Standardized Tools)

| MCP Tool | Input Parameters | Output & Behavior |
| :--- | :--- | :--- |
| **`classify_document`** | `text: str` | Normalizes and classifies raw text via calibrated ONNX `DistilBERT`, returning `category`, `confidence`, `auto_route` (`>= 0.80`), and `probabilities`. |
| **`search_documents`** | `query: str`, `corpus` (`"reference"` \| `"production"`), `top_k` (`1–20`) | Runs `HybridRerankRetriever` and returns ranked chunks (`chunk_id`, `doc_id`, `score`, `chunk_type`, `section_title`, truncated `content`). |
| **`answer_question`** | `query: str`, `corpus` (`"reference"` \| `"production"`), `top_k` (`1–20`) | Executes the grounded RAG pipeline (`gpt-oss-20b` + 6-layer guardrails) with inline `[N]` citations and `abstained` flag. |
| **`ingest_document`** | `file_path: str` | Validates path inside `data/uploads/`, parses, classifies, and auto-indexes into `corpus="production"` if `confidence >= 0.80` (or flags `requires_review` for HITL resumption via REST API). |

### C. Host Integration (`claude_desktop_config.json`) & Verification
Register the server in Claude Desktop or Cursor:

```json
{
  "mcpServers": {
    "doc-intel": {
      "command": "/path/to/doc_intel/idp/Scripts/python.exe",
      "args": ["-m", "mcp_server.server"],
      "cwd": "/path/to/doc_intel"
    }
  }
}
```

Or verify tool discovery and end-to-end execution locally via the pure-Python `stdio` client:
```bash
python -m scripts.test_mcp_client
```

---
## 9. Automated Testing & Quality Assurance

DocIntel includes a comprehensive `pytest` suite (`tests/`) split between **fast offline unit/agent tests** (for CI/CD without external database or LLM dependencies) and **live integration tests**, complemented by an end-to-end `stdio` MCP client check:

| Test Suite | Tests | Scope & Verified Guarantees |
| :--- | :---: | :--- |
| **`tests/test_guardrails.py`** | **12** | Direct prompt injection blocking, bidirectional PII/API key redaction (preserving ISO dates), control-token chunk sanitization, system prompt leakage prevention, zero-citation abstention enforcement, and strict numeric/date fact-checking against cited chunks. |
| **`tests/test_chunker.py`** | **5** | Structure-aware chunking across narrative sections (with title/page headers & overlap), short tables (`1 table_global` + atomic `table_row` chunks), long tables (`table_sub` batches with repeated headers), and hard token-window capping (`<= 500` tokens). |
| **`tests/test_agents_and_api.py`** | **8** | `MultiStepResearchAgent` sub-query decomposition, score-based deduplication, pre-LLM abstention gating (`< 0.35`), `DocumentRoutingAgent` HITL `interrupt()`/`resume()` flows (`approve`, `correct`, `reject`), and `/agents/*` FastAPI endpoints. |
| **`tests/test_api.py`** | **13** | Live FastAPI integration tests covering `/health`, `/metrics`, fail-closed `X-API-Key` authentication (`401`), Pydantic input validation (`422`), stateless `/classify`, and grounded `/search` & `/answer` endpoints. |
| **`scripts/test_mcp_client.py`** | **4 tools** | Spawns `mcp_server.server` over `stdio`, verifies tool discovery (`list_tools`), and executes `classify_document`, `search_documents`, `answer_question`, and `ingest_document`. |

```bash
# Run offline unit & agent tests (CI-ready, no external services required)
pytest tests/test_guardrails.py tests/test_chunker.py tests/test_agents_and_api.py -v

# Run full suite including live Neon & Groq API integration tests
pytest -v

# Verify MCP v2 stdio server end-to-end
python -m scripts.test_mcp_client
```















---

## Project Structure

```text
doc_intel/
├── app/                         # FastAPI REST application
│   ├── main.py                  # App entrypoint, lifespan singletons, middleware & error handlers
│   ├── state.py                 # Shared singleton lifecycle (DB, ONNX classifier, retriever)
│   ├── schemas.py               # Strict Pydantic v2 HTTP request/response contracts
│   ├── security.py              # X-API-Key RBAC (reader/admin) & slowapi rate limiting
│   ├── metrics.py               # Prometheus counters & latency histograms
│   └── routers/
│       ├── system.py            # GET /health, GET /metrics
│       ├── documents.py         # POST /classify, POST /documents, GET/DELETE /documents/{id}
│       └── rag.py               # POST /search, POST /answer
├── mcp_server/                  # Model Context Protocol (MCP v2) server
│   ├── server.py                # MCPServer stdio entrypoint & tool definitions
│   └── tools.py                 # Sandboxed tool implementations reusing app singletons
├── src/                         # Core ML, RAG & Agentic domain logic
│   ├── agents/
│   │   ├── research_agent.py    # LangGraph multi-step query decomposition & score-gated RAG
│   │   ├── routing_agent.py     # LangGraph document routing & HITL interrupt/resume workflow
│   │   └── evaluate_agents.py   # Trajectory, HITL & DeepEval benchmark suite for agents
│   ├── common/                  # ConfigManager, Neon SQLAlchemy engine, structured Logger
│   ├── inference/               # ONNX document classifier & Neon classification service
│   ├── ingestion/               # Multi-format file ingestor
│   ├── parsing/                 # Format-specific parsers (PDF, DOCX, XLSX, OCR)
│   ├── preprocessing/           # Text normalization & chunking
│   └── rag/
│       ├── generator.py         # Grounded Groq generator with inline citation parsing
│       ├── guardrails.py        # Input injection/PII & output leakage/citation guardrails
│       ├── evaluate_generation.py # DeepEval + Gemini judge benchmark script (40 queries)
│       └── retrievers/          # Dense (pgvector), Lexical (BM25), Hybrid RRF, Cross-Encoder
├── scripts/
│   └── test_mcp_client.py       # Pure-Python stdio MCP client verification script
├── tests/
│   └── test_api.py              # FastAPI integration & RBAC security test suite (pytest)
└── config.yaml                  # Centralized model, retrieval, threshold & generation settings
```

---

## Quickstart

### 1. Installation
```bash
git clone https://github.com<your-username>/doc_intel.git
cd doc_intel
python -m venv idp
source idp/bin/activate  # On Windows: idp\Scripts\activate
pip install -r requirements.txt
```

### 2. Environment Configuration
Create a `.env` file at the project root:
```env
# Database (Neon PostgreSQL + pgvector)
DATABASE_URL=postgresql://user:password@host/dbname?sslmode=require

# LLM Providers (Generator & Independent Judge)
GROQ_API_KEY=gsk_...
GEMINI_API_KEY=AIza...

# API Authentication Keys
ADMIN_API_KEY=your_admin_secret_key
READER_API_KEY=your_reader_secret_key

# Observability (LangSmith)
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=lsv2_...
LANGSMITH_PROJECT=doc-intel-rag
```


3. Run the FastAPI Server

bash uvicorn app.main:app --reload 
• Interactive Swagger UI: http://127.0.0
• Health Check: GET http://127.0.0
• Prometheus Metrics: GET http://127.0.0

4. Run the MCP v2 Server (Claude Desktop / Cursor)

Add the following entry to your claude_desktop_config.json:
json { "mcpServers": { "doc-intel": { "command": "/path/to/doc_intel/idp/Scripts/python.exe", "args": ["-m", "mcp_server.server"], "cwd": "/path/to/doc_intel" } } } 
Or verify all 4 MCP tools locally via the Python stdio client:
bash python -m scripts.test_mcp_client 

5. Run Tests & Evaluations

```bash

API integration & security tests

pytest tests/test_api.py -v

RAG generation benchmark (DeepEval + Gemini Judge)

python -m src.rag.evaluate_generation

LangGraph agents trajectory & HITL evaluation

python -m src.agents.evaluate_agents
```


Roadmap

• Containerize API and background workers with Docker (Dockerfile + docker-compose.yml).
• Connect Prometheus scraper and Grafana dashboard to GET /metrics for live latency/abstention monitoring.
• Expose MultiStepResearchAgent and DocumentRoutingAgent HITL endpoints directly on FastAPI (/agent/*).