"""engine/chunking.py — article-aware document chunking (Phase 2, pure Python).

Per the master KT document section 14:
- chunk size 180 words, overlap 30 words (starting configuration, not optimum)
- article-aware: legal provisions must not be split across chunks unless they
  exceed the chunk size themselves
- chunk text must stay within the embedding model's token limit (checked here)
- every chunk carries its source page, article number and section number
  where available

Input : list of (page_no, raw_text) pages
Output: list of chunk records: {"chunk_id", "article", "section", "page",
        "words", "text"}
"""

import re

ARTICLE_RE = re.compile(r"Article\s+(\d{1,3}[a-z]?)\s*(\[.*\])?\.?")
SECTION_RE = re.compile(r"^\s*\((\d+)\)\s")

# Lines that are page furniture or cover notes, not legal content. Every
# pattern below was verified against the actual Basic Law PDF (46 pages,
# gesetze-im-internet.de English translation).
NOISE_PATTERNS = [
    re.compile(r"^\s*Page\s+\d+\s+of\s+\d+\s*$", re.IGNORECASE),
    re.compile(r"^\s*Service provided by the Federal Ministry of Justice.*$", re.IGNORECASE),
    re.compile(r"^\s*and the Federal Office of Justice.*$", re.IGNORECASE),
    re.compile(r".*www\.gesetze-im-internet\.de.*$", re.IGNORECASE),
    re.compile(r".*im-internet\.de.*$", re.IGNORECASE),
    re.compile(r"^\s*\"Translations\"\.\s*$", re.IGNORECASE),
    re.compile(r"^\s*Übersetzung durch.*$"),
    re.compile(r"^\s*Kommers und Raymond Kerr.*$"),
    re.compile(r"^\s*Translated by.*$", re.IGNORECASE),
    re.compile(r"^\s*Kommers and Raymond Kerr.*$", re.IGNORECASE),
    re.compile(r"^\s*Stand:.*$"),
    re.compile(r"^\s*Version information:.*$", re.IGNORECASE),
    re.compile(r"^\s*Zur Nutzung dieser Übersetzung.*$"),
    re.compile(r"^\s*For conditions governing use of this translation.*$", re.IGNORECASE),
    # Bare cover title (the full title with publication info follows on the
    # next line and is kept — it is part of the promulgation formula).
    re.compile(r"^\s*Basic Law for the Federal Republic of Germany\s*$", re.IGNORECASE),
]


def clean_text(text):
    """Removes repeated page furniture (page numbers, running heads, footers).
    Deliberately conservative: only lines matching the known noise patterns."""
    kept = []
    for line in (text or "").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if any(p.match(stripped) for p in NOISE_PATTERNS):
            continue
        kept.append(stripped)
    return "\n".join(kept)


def _article_blocks(pages):
    """Splits the document into article-level blocks across page boundaries.

    Returns blocks: [{"article": "1" or None, "words": [(word, page), ...]}].
    Text before the first article header (preamble, headings) becomes one
    block with article=None."""
    blocks = []
    current = {"article": None, "words": []}
    for page_no, text in pages:
        for line in (text or "").splitlines():
            # A real article heading is the WHOLE line: "Article 12a" optionally
            # followed by a bracketed title. Sentence fragments that merely
            # start with "Article 90 …" (cross-references) must not split blocks.
            m = ARTICLE_RE.fullmatch(line.strip())
            if m:
                if current["words"] or current["article"] is not None:
                    blocks.append(current)
                current = {"article": m.group(1).lower(),
                           "words": [(w, page_no) for w in line.split()]}
            else:
                current["words"].extend((w, page_no) for w in line.split())
    if current["words"] or current["article"] is not None:
        blocks.append(current)
    return blocks


def _word_chunks(words_with_pages, size, overlap):
    """Slides a word window over (word, page) pairs."""
    step = max(1, size - overlap)
    chunks = []
    for start in range(0, len(words_with_pages), step):
        window = words_with_pages[start:start + size]
        if not window:
            break
        chunks.append({
            "words": [w for w, _ in window],
            "page": window[0][1],
        })
    return chunks


def _first_section(text):
    """Best-effort section (paragraph) number: the first '(n)' marker in the
    chunk. Chunk text is word-flattened, so line anchoring is not possible."""
    m = re.search(r"\((\d+)\)", text)
    return m.group(1) if m else ""


def chunk_document(pages, chunk_size=180, chunk_overlap=30,
                   max_tokens_per_chunk=512):
    """Chunks extracted pages article-aware. Raises ValueError if a chunk
    would exceed the embedding model's token limit (approx. 1.4 tokens/word)."""
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")
    chunks = []
    counter = 0  # global sequence: guarantees unique chunk IDs (ChromaDB keys)
    for block in _article_blocks(pages):
        for wc in _word_chunks(block["words"], chunk_size, chunk_overlap):
            counter += 1
            i = counter
            text = " ".join(wc["words"])
            if len(wc["words"]) * 1.4 > max_tokens_per_chunk:
                raise ValueError(
                    f"chunk of {len(wc['words'])} words (~{len(wc['words']) * 1.4:.0f} tokens) "
                    f"exceeds embedding limit {max_tokens_per_chunk}")
            chunks.append({
                "chunk_id": f"{block['article'] or 'PREAMBLE'}-{i:03d}",
                "article": block["article"] or "",
                "section": _first_section(text),
                "page": wc["page"],
                "words": len(wc["words"]),
                "text": text,
            })
    return chunks
