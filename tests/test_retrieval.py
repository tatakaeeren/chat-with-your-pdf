"""Standalone retrieval test script for Phase 3.

Tests: embed query -> store chunks -> retrieve top-k -> print with scores.
Run directly: python tests/test_retrieval.py
"""

import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
from backend.embeddings import EmbeddingProvider, get_embedding_provider
from backend.vectorstore import VectorStore
from backend.chunking import chunk_text

# ──────────────────────────── fixtures ────────────────────────────

SAMPLE_PAGES = [
    {"page_number": 1, "text": (
        "Artificial Intelligence refers to the simulation of human intelligence in machines. "
        "Machine learning allows systems to learn from data automatically. "
        "Neural networks are inspired by the biological neural networks in human brains."
    )},
    {"page_number": 2, "text": (
        "Retrieval-Augmented Generation (RAG) grounds language model responses in external data. "
        "Vector databases store semantic embeddings for efficient similarity search. "
        "ChromaDB is a popular open-source vector store for RAG applications."
    )},
    {"page_number": 3, "text": (
        "Python is a versatile programming language widely used in data science. "
        "FastAPI is a modern, high-performance web framework for building APIs with Python. "
        "Streamlit enables rapid development of interactive data applications."
    )},
]


@pytest.fixture(scope="module")
def embedding_provider():
    return get_embedding_provider()


@pytest.fixture
def fresh_store(tmp_path):
    """Create a fresh VectorStore using a temp directory."""
    return VectorStore(persist_dir=str(tmp_path / "chroma_test"))


@pytest.fixture
def session_id():
    return str(uuid.uuid4())


@pytest.fixture
def populated_store(fresh_store, embedding_provider, session_id):
    """Store with pre-ingested sample chunks."""
    chunks = chunk_text(SAMPLE_PAGES, source_filename="test_doc.pdf", chunk_size=100, overlap=10)
    texts = [c["text"] for c in chunks]
    embeddings = embedding_provider.embed(texts).tolist()
    fresh_store.add_chunks(session_id, chunks, embeddings)
    return fresh_store, session_id


# ──────────────────────────── embedding tests ────────────────────────────

def test_embed_single_string(embedding_provider):
    vec = embedding_provider.embed_query("What is machine learning?")
    assert isinstance(vec, list)
    assert len(vec) == 384  # all-MiniLM-L6-v2 dim


def test_embed_batch(embedding_provider):
    texts = ["Hello world", "Goodbye world", "Vector embeddings are cool"]
    vecs = embedding_provider.embed(texts)
    assert vecs.shape == (3, 384)


def test_embed_empty_list(embedding_provider):
    vecs = embedding_provider.embed([])
    assert vecs.shape == (0, 384)


def test_embeddings_are_normalized(embedding_provider):
    """L2-normalized embeddings should have unit norm (dot product = cosine sim)."""
    import numpy as np
    vecs = embedding_provider.embed(["test sentence for normalization"])
    norm = float(np.linalg.norm(vecs[0]))
    assert abs(norm - 1.0) < 1e-4, f"Expected unit norm, got {norm}"


# ──────────────────────────── vectorstore tests ────────────────────────────

def test_collection_created(fresh_store, session_id):
    fresh_store.get_or_create_collection(session_id)
    assert fresh_store.collection_exists(session_id)


def test_add_chunks_and_count(populated_store):
    store, sid = populated_store
    count = store.chunk_count(sid)
    assert count > 0


def test_query_returns_results(populated_store, embedding_provider):
    store, sid = populated_store
    query_vec = embedding_provider.embed_query("What is machine learning?")
    results = store.query(sid, query_vec, top_k=3)
    assert len(results) > 0
    assert all("text" in r for r in results)
    assert all("score" in r for r in results)


def test_query_scores_in_valid_range(populated_store, embedding_provider):
    store, sid = populated_store
    query_vec = embedding_provider.embed_query("RAG vector database")
    results = store.query(sid, query_vec, top_k=5)
    for r in results:
        assert 0.0 <= r["score"] <= 1.0, f"Score out of range: {r['score']}"


def test_query_sorted_by_score(populated_store, embedding_provider):
    store, sid = populated_store
    query_vec = embedding_provider.embed_query("Python FastAPI")
    results = store.query(sid, query_vec, top_k=5)
    scores = [r["score"] for r in results]
    assert scores == sorted(scores, reverse=True), "Results not sorted by descending score"


def test_deduplication(fresh_store, embedding_provider, session_id):
    """Adding the same chunks twice should not increase count."""
    chunks = chunk_text(SAMPLE_PAGES[:1], source_filename="dup.pdf", chunk_size=100, overlap=10)
    texts = [c["text"] for c in chunks]
    embeddings = embedding_provider.embed(texts).tolist()

    inserted1 = fresh_store.add_chunks(session_id, chunks, embeddings)
    inserted2 = fresh_store.add_chunks(session_id, chunks, embeddings)

    assert inserted2 == 0, "Duplicate chunks should not be inserted"
    assert fresh_store.chunk_count(session_id) == inserted1


def test_document_list(populated_store):
    store, sid = populated_store
    docs = store.get_document_list(sid)
    assert "test_doc.pdf" in docs


def test_nonexistent_session_returns_empty(fresh_store):
    results = fresh_store.query("nonexistent-session-id", [0.0] * 384, top_k=3)
    assert results == []


# ──────────────────────────── manual test ────────────────────────────

if __name__ == "__main__":
    import shutil
    import tempfile
    print("=== Phase 3 Retrieval Manual Test ===\n")

    provider = get_embedding_provider()
    print(f"Embedding model loaded: {provider.model_name} (dim={provider.dimension})")

    tmp_dir = Path(tempfile.mkdtemp(prefix="chroma_test_"))
    try:
        store = VectorStore(persist_dir=str(tmp_dir))
        sid = str(uuid.uuid4())

        chunks = chunk_text(SAMPLE_PAGES, source_filename="ai_notes.pdf", chunk_size=100, overlap=10)
        texts = [c["text"] for c in chunks]
        embeddings = provider.embed(texts, show_progress=True).tolist()
        inserted = store.add_chunks(sid, chunks, embeddings)
        print(f"\nInserted {inserted} chunks into session {sid[:8]}...")

        # Query test
        queries = [
            "What is machine learning?",
            "How does RAG work with vector databases?",
            "What Python web frameworks are popular?",
        ]
        for q in queries:
            print(f"\nQuery: '{q}'")
            qvec = provider.embed_query(q)
            results = store.query(sid, qvec, top_k=3)
            for r in results:
                print(f"  [score={r['score']:.3f}] p.{r['page_number']}: {r['text'][:100]}...")

        # Close client before cleanup to release file locks on Windows
        del store
    finally:
        try:
            shutil.rmtree(tmp_dir, ignore_errors=True)
        except Exception:
            pass  # Windows may still hold a lock briefly

    print("\nPhase 3 Test PASSED")
