"""ChromaDB vector store wrapper for session-isolated collections.

Each upload session gets its own named collection in a single persistent
ChromaDB client. Collections are named by session UUID to ensure isolation.

Supports:
- Creating/getting per-session collections
- Adding chunks with full metadata
- Querying by semantic similarity
- Content-hash deduplication
- Listing and deleting collections
"""

import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import chromadb
from chromadb.config import Settings

logger = logging.getLogger(__name__)

# Persistent database directory (gitignored via .gitignore)
_DEFAULT_PERSIST_DIR = str(
    Path(__file__).parent.parent / "data" / "chroma_db"
)


class VectorStore:
    """Wraps a ChromaDB PersistentClient and exposes per-session collections.

    One instance is shared across the FastAPI application lifetime.

    Args:
        persist_dir: Directory path for ChromaDB's SQLite + on-disk persistence.
    """

    def __init__(self, persist_dir: Optional[str] = None) -> None:
        """Initialize the persistent ChromaDB client.

        Args:
            persist_dir: Path to persist data. Defaults to ``data/chroma_db``.
        """
        self._persist_dir = persist_dir or _DEFAULT_PERSIST_DIR
        Path(self._persist_dir).mkdir(parents=True, exist_ok=True)
        logger.info("ChromaDB persistence dir: %s", self._persist_dir)
        self._client = chromadb.PersistentClient(path=self._persist_dir)

    # ── Collection management ──────────────────────────────────────────────

    def get_or_create_collection(self, session_id: str) -> chromadb.Collection:
        """Get or create a Chroma collection for the given session.

        Collection names are prefixed with ``session_`` to be descriptive.

        Args:
            session_id: UUID4 string identifying the session.

        Returns:
            The ChromaDB Collection object.
        """
        collection_name = self._collection_name(session_id)
        collection = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},  # use cosine distance
        )
        logger.debug("Using collection: %s", collection_name)
        return collection

    def collection_exists(self, session_id: str) -> bool:
        """Return True if a collection exists for the given session.

        Args:
            session_id: UUID4 string identifying the session.

        Returns:
            True if the collection exists, False otherwise.
        """
        collection_name = self._collection_name(session_id)
        existing = [c.name for c in self._client.list_collections()]
        return collection_name in existing

    def delete_collection(self, session_id: str) -> None:
        """Delete the collection for a session.

        Args:
            session_id: UUID4 string identifying the session.
        """
        collection_name = self._collection_name(session_id)
        try:
            self._client.delete_collection(name=collection_name)
            logger.info("Deleted collection: %s", collection_name)
        except Exception as exc:
            logger.warning("Could not delete collection %s: %s", collection_name, exc)

    def list_session_ids(self) -> List[str]:
        """Return all existing session IDs (from collection names).

        Returns:
            List of session ID strings.
        """
        prefix = "session_"
        return [
            c.name[len(prefix):]
            for c in self._client.list_collections()
            if c.name.startswith(prefix)
        ]

    # ── Ingestion ──────────────────────────────────────────────────────────

    def add_chunks(
        self,
        session_id: str,
        chunks: List[Dict[str, Any]],
        embeddings: List[List[float]],
    ) -> int:
        """Add chunks and their pre-computed embeddings to the session collection.

        Performs content-hash deduplication — duplicate chunks are silently
        skipped.

        Args:
            session_id: UUID4 string identifying the session.
            chunks: List of chunk dicts as returned by ``chunking.chunk_text()``.
            embeddings: Parallel list of embedding vectors (one per chunk).

        Returns:
            Number of new (non-duplicate) chunks actually inserted.
        """
        if not chunks:
            return 0

        collection = self.get_or_create_collection(session_id)

        # Fetch existing content hashes to detect duplicates
        existing = collection.get(include=["metadatas"])
        existing_hashes = {
            meta["content_hash"]
            for meta in (existing["metadatas"] or [])
            if meta and "content_hash" in meta
        }

        ids, vectors, documents, metadatas = [], [], [], []

        for chunk, embedding in zip(chunks, embeddings):
            content_hash = str(chunk.get("content_hash", ""))
            if content_hash in existing_hashes:
                logger.debug("Skipping duplicate chunk (hash=%s)", content_hash[:12])
                continue

            ids.append(str(chunk["chunk_id"]))
            vectors.append(embedding)
            documents.append(str(chunk["text"]))
            metadatas.append({
                "source_filename": str(chunk["source_filename"]),
                "page_number": int(chunk["page_number"]),
                "chunk_index": int(chunk["chunk_index"]),
                "token_count": int(chunk["token_count"]),
                "content_hash": content_hash,
            })
            existing_hashes.add(content_hash)

        if ids:
            collection.add(
                ids=ids,
                embeddings=vectors,
                documents=documents,
                metadatas=metadatas,
            )
            logger.info(
                "Inserted %d chunks into session '%s' (skipped %d duplicates)",
                len(ids), session_id, len(chunks) - len(ids),
            )
        return len(ids)

    # ── Retrieval ──────────────────────────────────────────────────────────

    def query(
        self,
        session_id: str,
        query_embedding: List[float],
        top_k: int = 5,
        source_filename: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Retrieve the top-k most similar chunks for a query embedding.

        Args:
            session_id: UUID4 string identifying the session.
            query_embedding: The query's embedding vector.
            top_k: Number of results to return.
            source_filename: If provided, filter results to only this source file.

        Returns:
            List of result dicts, each containing:
            - "text" (str): The chunk text.
            - "score" (float): Cosine similarity score (higher = more similar).
            - "source_filename" (str): Source PDF filename.
            - "page_number" (int): Source page number.
            - "chunk_index" (int): Chunk sequential index.
            - "chunk_id" (str): Chunk identifier.
        """
        if not self.collection_exists(session_id):
            logger.warning("No collection found for session '%s'", session_id)
            return []

        collection = self.get_or_create_collection(session_id)
        where_filter = None
        if source_filename:
            where_filter = {"source_filename": {"$eq": source_filename}}

        try:
            results = collection.query(
                query_embeddings=[query_embedding],
                n_results=min(top_k, collection.count()),
                where=where_filter,
                include=["documents", "metadatas", "distances"],
            )
        except Exception as exc:
            logger.error("ChromaDB query failed: %s", exc)
            return []

        hits = []
        for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            # Chroma returns cosine *distance* (0=identical, 2=opposite).
            # Convert to similarity: similarity = 1 - distance/2
            similarity = float(1.0 - dist / 2.0)
            hits.append({
                "text": doc,
                "score": round(similarity, 4),
                "source_filename": meta.get("source_filename", ""),
                "page_number": meta.get("page_number", 0),
                "chunk_index": meta.get("chunk_index", 0),
                "chunk_id": results["ids"][0][len(hits)],
            })

        return sorted(hits, key=lambda x: x["score"], reverse=True)

    def get_document_list(self, session_id: str) -> List[str]:
        """Return a unique list of source filenames in the session collection.

        Args:
            session_id: UUID4 string identifying the session.

        Returns:
            Sorted list of distinct source filenames.
        """
        if not self.collection_exists(session_id):
            return []
        collection = self.get_or_create_collection(session_id)
        result = collection.get(include=["metadatas"])
        filenames = {
            meta["source_filename"]
            for meta in (result["metadatas"] or [])
            if meta and "source_filename" in meta
        }
        return sorted(filenames)

    def chunk_count(self, session_id: str) -> int:
        """Return the number of chunks stored for a session.

        Args:
            session_id: UUID4 string identifying the session.

        Returns:
            Integer chunk count.
        """
        if not self.collection_exists(session_id):
            return 0
        return self.get_or_create_collection(session_id).count()

    # ── Helpers ────────────────────────────────────────────────────────────

    @staticmethod
    def _collection_name(session_id: str) -> str:
        """Return the Chroma collection name for a session.

        Args:
            session_id: UUID4 string identifying the session.

        Returns:
            Collection name string.
        """
        return f"session_{session_id}"


# ── Module-level singleton ─────────────────────────────────────────────────

_store_instance: VectorStore | None = None


def get_vector_store(persist_dir: Optional[str] = None) -> VectorStore:
    """Return the module-level singleton VectorStore (lazy-initialized).

    Args:
        persist_dir: Optional override for the persistence directory.

    Returns:
        The shared VectorStore instance.
    """
    global _store_instance
    if _store_instance is None:
        _store_instance = VectorStore(persist_dir=persist_dir)
    return _store_instance
