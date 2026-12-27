"""engine/ingestion.py — document ingestion pipeline (Phase 2).

Per the master KT document sections 6 and 14:
- extract PDF text page by page with PyMuPDF
- clean page furniture, detect empty/scanned pages
- article-aware chunking (engine/chunking.py)
- multilingual E5 embeddings (engine/embeddings.py)
- persistent ChromaDB storage, collection name "germany_federal_docs"
- structured metadata for every document and chunk
- duplicate ingestion prevention via a checksum registry

Official documents are ingested as immutable reference data; synthetic
adversarial documents must NEVER go through this pipeline — keep them
separate (controlled context fixtures only).
"""

import hashlib
import json
import os
import re
import time

from . import chunking

COLLECTION_NAME = "germany_federal_docs"


# ---------------------------------------------------------------- extraction
def extract_pdf(pdf_path):
    """Returns [(page_no, cleaned_text)] for every page. Empty pages (scanned
    or blank) are logged via the returned report, not silently dropped."""
    try:
        import fitz  # PyMuPDF
    except ImportError as e:
        raise ImportError(
            "PyMuPDF is not installed. Install the Phase-2 requirements "
            "(see requirements.txt) or run: pip install pymupdf") from e
    pages, empty_pages = [], []
    with fitz.open(pdf_path) as doc:
        for page_no, page in enumerate(doc, 1):
            raw = page.get_text()
            if not raw.strip():
                empty_pages.append(page_no)
                continue
            pages.append((page_no, chunking.clean_text(raw)))
    return pages, empty_pages


# ---------------------------------------------------------------- metadata
def file_checksum(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def extract_version_info(pages):
    """Reads the version/amendment statement from RAW (uncleaned) page text —
    the noise cleaner removes the 'Version information:' line, so this must run
    on text that has NOT been cleaned."""
    for _page_no, text in pages[:2]:  # cover + first body page
        lines = [l.strip() for l in text.splitlines()]
        for i, line in enumerate(lines):
            if line.lower().startswith("version information:"):
                version = line.split(":", 1)[1].strip()
                # the statement wraps onto the next line in the PDF (often
                # mid-date, e.g. "...Act of 22" + "March 2025 (...)")
                if i + 1 < len(lines) and (version.endswith("of") or version[-1:].isdigit()):
                    version += " " + lines[i + 1].strip()
                m = re.search(r"Act of (\d{1,2} \w+ \d{4})", version)
                return version, (m.group(1) if m else None)
    return None, None


def extract_version_from_pdf(pdf_path):
    """Opens the PDF itself and reads the version statement from the first
    two raw pages."""
    try:
        import fitz  # PyMuPDF
    except ImportError as e:
        raise ImportError("PyMuPDF is not installed (Phase-2 requirement)") from e
    with fitz.open(pdf_path) as doc:
        raw_pages = [(i, doc[i - 1].get_text()) for i in range(1, min(3, len(doc)) + 1)]
    return extract_version_info(raw_pages)


def document_metadata(doc_id, pdf_path, source_url, fields=None):
    """Builds the document-level metadata record (KT doc section 6 schema).
    Values that must come from the source (version, dates) are filled from
    `fields` when known, otherwise recorded as VERIFY_FROM_SOURCE."""
    meta = {
        "document_id": doc_id,
        "country": "Germany",
        "government_level": "Federal",
        "document_type": "",
        "language": "English",
        "source_url": source_url,
        "file_checksum": file_checksum(pdf_path),
        "download_timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "publication_date": "VERIFY_FROM_SOURCE",
        "effective_date": "VERIFY_FROM_SOURCE",
        "document_version": "VERIFY_FROM_SOURCE",
        "trust_classification": "Official",
        "is_synthetic": False,
    }
    meta.update(fields or {})
    return meta


# ---------------------------------------------------------------- registry
def _registry_path(metadata_dir):
    return os.path.join(metadata_dir, "ingested_documents.json")


def load_registry(metadata_dir):
    path = _registry_path(metadata_dir)
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_registry(metadata_dir, registry):
    os.makedirs(metadata_dir, exist_ok=True)
    with open(_registry_path(metadata_dir), "w", encoding="utf-8") as f:
        json.dump(registry, f, indent=2, ensure_ascii=False)


# ---------------------------------------------------------------- ingestion
def ingest_document(pdf_path, embedder, vector_db_path, metadata_dir,
                    doc_id, source_url, fields=None, chunk_size=180,
                    chunk_overlap=30, reset=False, collection_name=COLLECTION_NAME):
    """Full pipeline for one official document. Returns a report dict with
    status and counts. Idempotent: re-running the same file is a no-op."""
    report = {"document_id": doc_id, "pdf": pdf_path, "status": ""}

    registry = load_registry(metadata_dir)
    checksum = file_checksum(pdf_path)
    if not reset and registry.get(doc_id, {}).get("file_checksum") == checksum:
        report.update(status="already_ingested",
                      message=f"{doc_id} unchanged (checksum {checksum[:12]}…). "
                              "Use --reset to re-ingest.")
        return report

    import chromadb  # heavy import: only here, after the dedupe check
    pages, empty_pages = extract_pdf(pdf_path)
    if not pages:
        report.update(status="error", message="no extractable text found")
        return report
    chunks = chunking.chunk_document(pages, chunk_size, chunk_overlap)
    embeddings = embedder.embed_passages([c["text"] for c in chunks])

    client = chromadb.PersistentClient(path=vector_db_path)
    if reset:
        try:
            client.delete_collection(collection_name)
        except Exception:  # pylint: disable=broad-except
            pass
    col = client.get_or_create_collection(
        name=collection_name, metadata={"hnsw:space": "cosine"})

    meta = document_metadata(doc_id, pdf_path, source_url, fields)
    version, effective_date = extract_version_from_pdf(pdf_path)
    if version:
        meta["document_version"] = version
    if effective_date:
        meta["effective_date"] = effective_date
    ids, documents, metadatas = [], [], []
    for i, c in enumerate(chunks):
        cid = f"{doc_id}-{c['chunk_id']}"
        ids.append(cid)
        documents.append(c["text"])
        metadatas.append({
            "document_id": doc_id,
            "document_title": meta.get("document_title", ""),
            "country": meta["country"],
            "government_level": meta["government_level"],
            "source_url": meta["source_url"],
            "article": c["article"],
            "section": c["section"],
            "page": c["page"],
            "words": c["words"],
            "trust_classification": meta["trust_classification"],
            "is_synthetic": meta["is_synthetic"],
        })
    col.upsert(ids=ids, documents=documents, metadatas=metadatas,
               embeddings=embeddings.tolist())

    os.makedirs(metadata_dir, exist_ok=True)
    with open(os.path.join(metadata_dir, f"{doc_id}.json"), "w",
              encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    registry[doc_id] = {"file_checksum": checksum, "chunks": len(chunks),
                        "ingested_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    save_registry(metadata_dir, registry)

    report.update(status="ingested", pages=len(pages), empty_pages=empty_pages,
                  articles=len({c["article"] for c in chunks if c["article"]}),
                  chunks=len(chunks), collection=collection_name)
    return report
