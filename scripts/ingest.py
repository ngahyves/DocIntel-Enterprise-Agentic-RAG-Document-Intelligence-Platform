import sys
from src.ingestion.ingestor import DocumentIngestor

if len(sys.argv) < 2:
    raise SystemExit("Usage: python -m scripts.ingest <file-path>")

for item in DocumentIngestor().ingest_file(sys.argv[1]):
    print(f"OK -> {item['doc_id']} ({item['parse_method']}, {item['char_count']} chars)")
