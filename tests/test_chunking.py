"""Tests for engine/chunking.py — pure Python, no heavy dependencies.

Uses a SYNTHETIC mini "constitution" (not real legal text) as fixture.
"""

import pytest

from engine.chunking import clean_text, chunk_document


FAKE_PAGES = [
    (1, "\n".join([
        "Basic Law for the Federal Republic of Germany",   # running head (noise)
        "Preamble",
        "Conscious of their responsibility before the people, the drafters "
        "adopt this Constitution.",
        "Page 1 of 3",                                     # footer (noise)
    ])),
    (2, "\n".join([
        "Basic Law for the Federal Republic of Germany",
        "Article 1 [Human dignity]",
        "(1) Human dignity shall be inviolable.",
        "(2) The people acknowledge inviolable and inalienable human rights.",
        "Page 2 of 3",
    ])),
    (3, "\n".join([
        "Basic Law for the Federal Republic of Germany",
        "Article 2 [Personal freedoms]",
        "(1) Every person shall have the right to free development of his "
        "personality insofar as he does not violate the rights of others.",
        "Page 3 of 3",
    ])),
]


def test_clean_text_removes_page_furniture():
    cleaned = clean_text(FAKE_PAGES[0][1])
    assert "Page 1 of 3" not in cleaned
    assert "Basic Law for the Federal Republic of Germany" not in cleaned
    assert "Preamble" in cleaned


def test_chunk_document_is_article_aware():
    chunks = chunk_document(FAKE_PAGES, chunk_size=180, chunk_overlap=30)
    arts = {c["article"] for c in chunks}
    assert "1" in arts and "2" in arts
    # article 1 content is not mixed into the preamble chunk
    pre = [c for c in chunks if c["article"] == ""]
    assert pre and "inviolable" not in pre[0]["text"]


def test_chunk_page_attribution():
    chunks = chunk_document(FAKE_PAGES, chunk_size=180, chunk_overlap=30)
    a1 = next(c for c in chunks if c["article"] == "1")
    a2 = next(c for c in chunks if c["article"] == "2")
    assert a1["page"] == 2
    assert a2["page"] == 3


def test_chunk_sizes_respected():
    words = " ".join(f"word{i}" for i in range(500))
    pages = [(1, "Article 3\n" + words)]
    chunks = chunk_document(pages, chunk_size=100, chunk_overlap=20)
    assert all(c["words"] <= 100 for c in chunks)
    assert len(chunks) >= 5  # 500 words / (100-20) step


def test_chunk_overlap_guard():
    with pytest.raises(ValueError):
        chunk_document([(1, "Article 3\n some words")],
                       chunk_size=50, chunk_overlap=60)


def test_section_detection():
    pages = [(1, "Article 1\n(1) first paragraph text here.\n(2) second.")]
    chunks = chunk_document(pages, chunk_size=180, chunk_overlap=30)
    assert chunks[0]["section"] == "1"
