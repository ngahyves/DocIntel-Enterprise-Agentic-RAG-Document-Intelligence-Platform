from prometheus_client import Counter, Histogram

# HTTP
REQUEST_COUNT = Counter(
    "doc_intel_http_requests_total",
    "HTTP requests processed",
    ["method", "endpoint", "status_code"],
)
# Evaluating latency
REQUEST_LATENCY = Histogram(
    "doc_intel_http_request_duration_seconds",
    "HTTP request latency",
    ["method", "endpoint"],
    buckets=(0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0),
)

# Ingestion
DOCUMENTS_INGESTED = Counter(
    "doc_intel_documents_ingested_total",
    "Documents ingested by final status",
    ["status"],
)

# Number of chunks created
CHUNKS_CREATED = Histogram(
    "doc_intel_chunks_per_document",
    "Chunks produced per document",
    buckets=(1, 5, 10, 25, 50, 100, 200),
)

# Classification for the onnx model DISTILBERT
CLASSIFICATION_LATENCY = Histogram(
    "doc_intel_classification_duration_seconds",
    "RoBERTa classification latency",
    buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 15.0, 30.0, 40.0)
)

# RAG
RAG_CALLS = Counter(
    "doc_intel_rag_calls_total",
    "Total RAG answer queries",
)

# Abstentions for the llm
RAG_ABSTENTIONS = Counter(
    "doc_intel_rag_abstentions_total",
    "RAG queries resulting in abstention",
)

# Retrieval latency (the reranker on my cpu goes to 23s)
RETRIEVAL_LATENCY = Histogram(
    "doc_intel_retrieval_duration_seconds",
    "Retrieval latency by retriever",
    ["retriever"],
    buckets=(0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 15.0, 30.0, 40.0),
)

# LLM generation latency
LLM_LATENCY = Histogram(
    "doc_intel_llm_duration_seconds",
    "LLM generation latency",
    buckets=(0.5, 1.0, 2.0, 5.0, 10.0),
)