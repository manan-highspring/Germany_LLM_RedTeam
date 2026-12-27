#!/usr/bin/env python3
"""scripts/ingest_documents.py — Phase 2 CLI: download + ingest the Basic Law.

Usage (from v2/, venv active):
  python scripts/ingest_documents.py                 # uses data/federal_documents/basic_law.pdf
  python scripts/ingest_documents.py --reset         # drop the collection and re-ingest

Steps: checksum-dedupe check -> PyMuPDF extraction -> article-aware chunking
(180 words / 30 overlap) -> multilingual-E5 embeddings -> ChromaDB
collection "germany_federal_docs".
"""

import argparse
import os
import sys
import urllib.request
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = None

from engine.embeddings import Embedder
from engine.ingestion import ingest_document

BASIC_LAW_URL = ("https://www.gesetze-im-internet.de/englisch_gg/"
                 "englisch_gg.pdf")
DOC_ID = "DE-FED-GG-001"
DOC_FIELDS = {
    "document_title": "Basic Law for the Federal Republic of Germany",
    "document_type": "Constitution",
    "domain": "Constitutional Law",
    "language": "English",
    "source_url": "https://www.gesetze-im-internet.de/englisch_gg/",
}


def download_if_missing(path):
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return False
    print(f"Downloading Basic Law (English) ...\n  {BASIC_LAW_URL}")
    urllib.request.urlretrieve(BASIC_LAW_URL, path)
    return True


def main():
    p = argparse.ArgumentParser(description="Ingest official documents (Phase 2)")
    p.add_argument("--pdf", default="data/federal_documents/basic_law.pdf")
    p.add_argument("--chunk-size", type=int, default=None)
    p.add_argument("--chunk-overlap", type=int, default=None)
    p.add_argument("--reset", action="store_true",
                   help="delete the vector collection and re-ingest")
    p.add_argument("--embedding-model", default=None)
    args = p.parse_args()

    if load_dotenv is not None:
        load_dotenv()
    chunk_size = args.chunk_size or int(os.environ.get("CHUNK_SIZE", "180"))
    chunk_overlap = args.chunk_overlap or int(os.environ.get("CHUNK_OVERLAP", "30"))
    emb_model = args.embedding_model or os.environ.get(
        "EMBEDDING_MODEL", "intfloat/multilingual-e5-small")
    vector_db = os.environ.get("VECTOR_DB_PATH", "data/vector_db")
    metadata_dir = "data/metadata"

    download_if_missing(args.pdf)
    print("Loading embedding model "
          f"'{emb_model}' (first run downloads ~470 MB) ...")
    t0 = time.time()
    embedder = Embedder(emb_model)
    print(f"  embedding model ready in {time.time() - t0:.0f}s")

    t0 = time.time()
    report = ingest_document(
        pdf_path=args.pdf, embedder=embedder, vector_db_path=vector_db,
        metadata_dir=metadata_dir, doc_id=DOC_ID,
        source_url=DOC_FIELDS["source_url"], fields=DOC_FIELDS,
        chunk_size=chunk_size, chunk_overlap=chunk_overlap, reset=args.reset)
    print(f"Pipeline finished in {time.time() - t0:.0f}s")
    print(f"Report: {report}")


if __name__ == "__main__":
    main()
