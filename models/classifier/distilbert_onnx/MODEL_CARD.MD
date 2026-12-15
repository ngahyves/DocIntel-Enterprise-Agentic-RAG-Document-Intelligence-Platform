# Model Card — Enterprise Document Classifier (`distilbert_v1_onnx`)

## 1. Model Overview
* **Model ID:** `distilbert_v1_onnx`
* **Training Paradigm:** Supervised Fine-Tuning (SFT) with Class-Weighted Cross-Entropy and **Label Smoothing (`0.1`)**
* **Base Architecture:** `distilbert-base-uncased` (66M parameters, fine-tuned end-to-end)
* **Export Format:** ONNX (`opset 17`, `do_constant_folding=True`), verified numerical parity against PyTorch (`max_diff = 1.43e-06`)
* **Task:** 4-class enterprise document routing (`administrative`, `financial`, `knowledge_reference`, `operational`)
* **Target Runtime:** CPU inference via `onnxruntime` (zero PyTorch dependency in production)

## 2. Training Data & Anti-Leakage Protocol
* **Dataset:** `documents_final.db` (`812` multi-format documents across OCR receipts/forms, native/scanned PDFs, spreadsheets, corporate emails, and structured JSON/YAML/XML configs).
* **Label Curation:** Hybrid deterministic domain rules + LLM Teacher annotation (`Qwen/Qwen2.5-7B-Instruct` constrained first-token scoring, 100% audited).
* **Splitting Strategy:** `StratifiedGroupKFold(n_splits=7)` grouping near-duplicates ($\ge 0.90$ TF-IDF cosine similarity) — **`Train: 580` | `Validation: 116` | `Held-Out Test: 116`**, with **0 cross-split near-duplicate leakage**.
* **Input Normalization:** Canonical `TextNormalizer` (NFKC Unicode normalization, parser header/table artifact stripping, PDF hyphenation repair).

## 3. Supervised Fine-Tuning & Calibration Configuration
* **Objective Function:** Class-weighted `CrossEntropyLoss(weight=class_weights, label_smoothing=0.1)` (controlled validation ablation confirmed a **+1.16 Macro-F1 gain** over standard cross-entropy without label smoothing: `0.8583` $\rightarrow$ `0.8699`).
* **Optimizer & Schedule:** `AdamW` (`lr=3e-5`, `weight_decay=0.05`), cosine learning rate schedule with 10% warmup, `batch_size=16`, `max_length=512`, `seq_classif_dropout=0.3`, early stopping on Validation Macro-F1 (best checkpoint at Epoch 4).
* **Post-Hoc Probability Calibration:** Scalar Temperature Scaling ($T = 0.6395$) fitted exclusively on `val_df` to minimize Negative Log-Likelihood.
* **Human-in-the-Loop (HITL) Routing Policy:** Confidence threshold $\tau = 0.80$ (`auto_route = True` if $\max_c P(y=c|x) \ge 0.80$, else `status = 'requires_review'`).

## 4. Held-Out Evaluation Metrics (`test_df` — 116 Unseen Documents)

| Metric | Validation (`116 docs`) | Held-Out Test (`116 docs`) |
| :--- | :---: | :---: |
| **Macro-F1** | `0.8699` | **`0.8831`** |
| **Weighted-F1** | `0.8959` | **`0.8884`** |
| **Accuracy** | `89.66%` | **`88.79%`** |
| **Inference Latency (GPU batch)** | `16.101 ms/doc` | **`15.203 ms/doc`** |
| **Calibrated ECE** | — | **`0.0558`** |
| **Calibrated Log-Loss (NLL)** | — | **`0.3345`** |
| **HITL Auto-Routing ($\tau = 0.80$)** | — | **`87.9%` coverage (`102/116`) at `95.1%` accuracy** |

### Per-Class Held-Out Test Performance

| Category | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **`administrative`** | `0.9333` | `0.9333` | `0.9333` | `30` |
| **`financial`** | `0.9459` | `0.8333` | `0.8861` | `42` |
| **`knowledge_reference`** | `0.9167` | `0.8800` | `0.8980` | `25` |
| **`operational`** | `0.7200` | `0.9474` | `0.8182` | `19` |

## 5. Intended Use & Limitations
* **Intended Use:** Automated ingestion triage and metadata enrichment for downstream structured extraction (`financial` / `administrative`) and hybrid vector search (`RAG`).
* **Limitations:**
  * Documents exceeding `512` subword tokens are truncated at the head; very long multi-page reports whose discriminative signals appear only on trailing pages may exhibit lower confidence and be routed to human review.
  * Trained primarily on English corporate/public datasets; non-English documents require re-evaluation before production routing.

