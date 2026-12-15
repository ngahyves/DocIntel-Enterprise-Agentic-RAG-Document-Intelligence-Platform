import sys
from src.inference.classify_service import DocumentClassificationService

"""
for all docs in the database(category IS NULL): python -m scripts.classify
for a specific document in the database: python -m scripts.classify inference_financial_reports_000

"""

service = DocumentClassificationService()
doc_ids = sys.argv[1:]

results = service.classify_documents(doc_ids) if doc_ids else service.classify_unclassified()

for r in results:
    print(f"OK -> {r['doc_id']} | {r['category']} ({r['confidence']:.2%}) -> {r['status']}")
