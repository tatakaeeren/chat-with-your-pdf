"""Phase 4 manual test: LLM provider + RAG chain end-to-end.

Tests:
1. GroqProvider connectivity (API call with simple prompt)
2. Full RAG pipeline: ingest sample pages → ask 4 questions → check for hallucination
3. Threshold fallback: query about an unrelated topic should return "I don't know"

Run: python tests/test_phase4.py
"""

import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from backend.llm_provider import get_llm_provider
from backend.rag_chain import run_rag
from backend.chunking import chunk_text
from backend.embeddings import get_embedding_provider
from backend.vectorstore import VectorStore


SAMPLE_PAGES = [
    {"page_number": 1, "text": (
        "Artificial Intelligence (AI) is the simulation of human intelligence by computer systems. "
        "The three main types of AI are narrow AI, general AI, and superintelligence. "
        "Machine learning is a subset of AI that learns patterns from data without being explicitly programmed."
    )},
    {"page_number": 2, "text": (
        "Retrieval-Augmented Generation (RAG) is an architecture that combines a retrieval system "
        "with a generative language model. RAG retrieves relevant document chunks from a vector "
        "database and feeds them as context to the LLM, reducing hallucination significantly. "
        "ChromaDB is an open-source vector database commonly used in RAG pipelines."
    )},
    {"page_number": 3, "text": (
        "The sentence-transformers library provides pre-trained models for computing dense text embeddings. "
        "The all-MiniLM-L6-v2 model produces 384-dimensional embeddings and runs locally without any API key. "
        "Cosine similarity is computed between query and chunk embeddings to rank retrieval results."
    )},
]

QUESTIONS = [
    ("What is machine learning?", True),     # Should answer from page 1
    ("How does RAG reduce hallucination?", True),   # Should answer from page 2
    ("What dimensions does all-MiniLM-L6-v2 produce?", True),  # Page 3
    ("What is the capital of France?", False),  # Out-of-scope → "I don't know"
]


def main():
    print("=== Phase 4: LLM Provider + RAG Chain Test ===\n")

    # ── Step 1: LLM provider health check ────────────────────────────────
    print("1. Testing LLM provider connectivity...")
    llm = get_llm_provider()
    ping_response = llm.generate(
        messages=[{"role": "user", "content": "Reply with exactly: OK"}],
        temperature=0.0,
        max_tokens=512,
    )
    print(f"   Provider response: '{ping_response.strip()[:80]}'")
    assert ping_response.strip(), "LLM provider returned empty response"
    print("   [OK] LLM provider is working\n")

    # -- Step 2: Ingest sample chunks into a fresh store -------------------
    print("2. Ingesting sample document...")
    import tempfile
    import shutil
    tmp_dir = Path(tempfile.mkdtemp(prefix="rag_test_"))
    try:
        store = VectorStore(persist_dir=str(tmp_dir))
        sid = str(uuid.uuid4())
        embedder = get_embedding_provider()

        chunks = chunk_text(SAMPLE_PAGES, source_filename="rag_notes.pdf", chunk_size=120, overlap=15)
        texts = [c["text"] for c in chunks]
        embeddings = embedder.embed(texts).tolist()
        inserted = store.add_chunks(sid, chunks, embeddings)
        print(f"   Inserted {inserted} chunks into session {sid[:8]}...\n")

        # ── Step 3: RAG Q&A with hallucination check ──────────────────────
        print("3. Running RAG Q&A (4 questions):\n")
        all_passed = True
        for question, expect_answer in QUESTIONS:
            result = run_rag(
                session_id=sid,
                question=question,
                llm=llm,
                store=store,
                similarity_threshold=0.35,
            )
            answer = result["answer"]
            below_threshold = result["below_threshold"]
            top_score = result["top_score"]

            # A question passes if:
            # - We expect an answer AND the model didn't fall back
            # - We don't expect an answer AND either: threshold cut it, OR LLM said "I don't know"
            idk_response = "i don't know" in answer.lower()
            if expect_answer:
                passed = not below_threshold and not idk_response
            else:
                passed = below_threshold or idk_response

            status = "PASS" if passed else "FAIL"
            if not passed:
                all_passed = False

            print(f"  [{status}] Q: {question}")
            print(f"         Top score: {top_score:.3f} | Below threshold: {below_threshold}")
            safe_answer = answer[:200].encode('ascii', errors='replace').decode('ascii')
            print(f"         A: {safe_answer}...")
            print()

        del store
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    if all_passed:
        print("Phase 4 Test PASSED [OK]")
    else:
        print("Phase 4 Test FAILED -- check above output")
        sys.exit(1)


if __name__ == "__main__":
    main()
