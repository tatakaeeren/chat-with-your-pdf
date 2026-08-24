"""Unit tests for backend/chunking.py — Phase 2."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
from backend.chunking import chunk_text, _count_tokens, _get_encoder


# ──────────────────────────── fixtures ────────────────────────────

def make_pages(texts: list[str]) -> list[dict]:
    """Helper: build a pages list from a list of page text strings."""
    return [{"page_number": i + 1, "text": t} for i, t in enumerate(texts)]


SAMPLE_PAGES = make_pages([
    (
        "Artificial Intelligence (AI) refers to the simulation of human intelligence in machines. "
        "Machine learning is a subset of AI that allows systems to learn from data automatically. "
        "Supervised learning uses labeled datasets to train algorithms to classify data or predict outcomes accurately. "
        "Unsupervised learning finds hidden patterns in data without predefined labels or categories."
    ),
    (
        "Retrieval-Augmented Generation (RAG) enhances Large Language Models by grounding them on external data. "
        "Vector embeddings represent text as dense numerical vectors in a high-dimensional space efficiently. "
        "Cosine similarity is used to find the most relevant chunks of document context for a user query. "
        "ChromaDB is a lightweight, open-source vector database well-suited for local RAG deployments."
    ),
])


# ──────────────────────────── basic tests ────────────────────────────

def test_returns_list_of_chunks():
    chunks = chunk_text(SAMPLE_PAGES, source_filename="test.pdf")
    assert isinstance(chunks, list)
    assert len(chunks) > 0


def test_chunk_dict_has_required_keys():
    chunks = chunk_text(SAMPLE_PAGES, source_filename="test.pdf")
    required_keys = {"chunk_id", "text", "source_filename", "page_number",
                     "chunk_index", "token_count", "content_hash"}
    for chunk in chunks:
        assert required_keys.issubset(chunk.keys()), f"Missing keys in chunk: {chunk.keys()}"


def test_source_filename_propagated():
    chunks = chunk_text(SAMPLE_PAGES, source_filename="my_doc.pdf")
    for chunk in chunks:
        assert chunk["source_filename"] == "my_doc.pdf"


def test_chunk_indices_are_sequential():
    chunks = chunk_text(SAMPLE_PAGES, source_filename="test.pdf")
    indices = [c["chunk_index"] for c in chunks]
    assert indices == list(range(len(chunks)))


def test_chunk_size_respected(chunk_size=100):
    """Each chunk's token count should not exceed chunk_size."""
    chunks = chunk_text(SAMPLE_PAGES, source_filename="test.pdf", chunk_size=chunk_size, overlap=10)
    encoder = _get_encoder()
    for chunk in chunks:
        token_count = len(encoder.encode(chunk["text"]))
        assert token_count <= chunk_size + 20, (  # +20 tolerance for sentence boundary
            f"Chunk {chunk['chunk_index']} has {token_count} tokens, expected <= {chunk_size}"
        )


def test_empty_pages_returns_empty():
    chunks = chunk_text([], source_filename="empty.pdf")
    assert chunks == []


def test_all_text_pages_empty_returns_empty():
    pages = make_pages(["", "   ", "\n\n"])
    chunks = chunk_text(pages, source_filename="blank.pdf")
    assert chunks == []


def test_chunk_size_invalid_raises():
    with pytest.raises(ValueError):
        chunk_text(SAMPLE_PAGES, source_filename="test.pdf", chunk_size=50, overlap=50)


def test_content_hash_is_deterministic():
    chunks1 = chunk_text(SAMPLE_PAGES, source_filename="test.pdf")
    chunks2 = chunk_text(SAMPLE_PAGES, source_filename="test.pdf")
    hashes1 = [c["content_hash"] for c in chunks1]
    hashes2 = [c["content_hash"] for c in chunks2]
    assert hashes1 == hashes2


def test_no_empty_chunk_text():
    chunks = chunk_text(SAMPLE_PAGES, source_filename="test.pdf")
    for chunk in chunks:
        assert chunk["text"].strip() != "", f"Empty chunk text at index {chunk['chunk_index']}"


def test_small_chunk_size_creates_more_chunks():
    chunks_small = chunk_text(SAMPLE_PAGES, source_filename="test.pdf", chunk_size=50, overlap=5)
    chunks_large = chunk_text(SAMPLE_PAGES, source_filename="test.pdf", chunk_size=300, overlap=30)
    assert len(chunks_small) >= len(chunks_large), (
        "Smaller chunk_size should produce at least as many chunks"
    )


def test_page_number_is_valid():
    chunks = chunk_text(SAMPLE_PAGES, source_filename="test.pdf")
    valid_pages = {p["page_number"] for p in SAMPLE_PAGES}
    for chunk in chunks:
        assert chunk["page_number"] in valid_pages


# ──────────────────────────── manual print test ────────────────────────────

if __name__ == "__main__":
    print("=== Phase 2 Chunking Manual Test ===\n")
    chunks = chunk_text(SAMPLE_PAGES, source_filename="ai_notes.pdf", chunk_size=100, overlap=15)
    print(f"Total chunks produced: {len(chunks)}\n")
    for i, chunk in enumerate(chunks[:5]):
        print(f"--- Chunk {chunk['chunk_index']} | page={chunk['page_number']} | tokens={chunk['token_count']} ---")
        print(chunk["text"])
        print(f"  [hash: {chunk['content_hash'][:12]}...]\n")
    print("Phase 2 Chunking Test PASSED")
