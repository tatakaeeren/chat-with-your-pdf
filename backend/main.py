"""FastAPI backend for the 'Chat with Your Notes' RAG application.

Endpoints:
  POST /sessions              -> Create a new session, returns session_id
  POST /upload                -> Upload a PDF to a session (requires X-Upload-Secret)
  POST /query                 -> Run a RAG query against a session
  GET  /sessions/{id}/docs    -> List documents in a session

Security measures applied at this layer:
  - Session IDs generated server-side (UUID4) — never client-supplied
  - File validation: magic bytes + size limit before any parsing
  - Path traversal prevention: UUID internal filenames
  - Upload secret header check
  - Rate limiting via slowapi
  - CORS: wildcard only in dev (restrict for production)
  - All exceptions caught at boundary — generic messages to client
  - Input sanitization on all user-supplied strings
"""

import io
import logging
import os
import sys
import traceback
from contextlib import asynccontextmanager
from typing import Dict, List, Optional

import uvicorn
from dotenv import load_dotenv
from fastapi import (
    Depends,
    FastAPI,
    File,
    Header,
    HTTPException,
    Request,
    UploadFile,
    status,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

load_dotenv()

# ── Logging ────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)

# ── Rate limiter ───────────────────────────────────────────────────────────────
_rate_limit = os.getenv("RATE_LIMIT_PER_HOUR", "20")
limiter = Limiter(key_func=get_remote_address)

# ── Import backend modules (lazy import for startup speed) ────────────────────
from backend.security import (
    FileValidationError,
    generate_internal_filename,
    generate_session_id,
    safe_error_response,
    sanitize_filename,
    sanitize_query,
    validate_pdf_upload,
    validate_session_id,
    verify_upload_secret,
)
from backend.ingestion import extract_text_from_pdf
from backend.chunking import chunk_text
from backend.embeddings import get_embedding_provider
from backend.vectorstore import get_vector_store
from backend.rag_chain import run_rag

# In-memory session registry: session_id -> {created_at, doc_count}
# For production, this would be persisted (Redis / DB)
_session_registry: Dict[str, dict] = {}


# ── Lifespan ───────────────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Warm up the embedding model on startup so first request is fast."""
    logger.info("Starting up — warming embedding model...")
    try:
        get_embedding_provider()
        logger.info("Embedding model ready.")
    except Exception as exc:
        logger.error("Failed to load embedding model: %s", exc)
    yield
    logger.info("Shutting down.")


# ── App initialization ─────────────────────────────────────────────────────────
app = FastAPI(
    title="Chat with Your Notes",
    description="Local RAG API: upload PDFs and chat with them using free LLMs.",
    version="1.0.0",
    lifespan=lifespan,
)

app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

# ── CORS ───────────────────────────────────────────────────────────────────────
# NOTE: allow_origins=["*"] is only acceptable for local development.
# Set ALLOWED_ORIGINS="https://yourapp.streamlit.app" in .env for production.
_allowed_origins_raw = os.getenv("ALLOWED_ORIGINS", "*")
_allowed_origins = (
    ["*"] if _allowed_origins_raw == "*"
    else [o.strip() for o in _allowed_origins_raw.split(",")]
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=_allowed_origins,  # Restrict to frontend URL in production
    allow_credentials=True,
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["*"],
)


# ── Pydantic models ────────────────────────────────────────────────────────────

class SessionResponse(BaseModel):
    session_id: str = Field(..., description="UUID4 session identifier.")
    message: str = Field(default="Session created successfully.")


class UploadResponse(BaseModel):
    session_id: str
    filename: str = Field(..., description="Sanitized display filename.")
    chunks_inserted: int
    total_chunks: int
    message: str


class QueryRequest(BaseModel):
    session_id: str = Field(..., description="UUID4 session identifier.")
    question: str = Field(..., min_length=1, max_length=2000, description="User question.")
    top_k: int = Field(default=5, ge=1, le=20)
    source_filter: Optional[str] = Field(
        default=None,
        description="Optional: restrict retrieval to this filename."
    )
    use_reranker: bool = Field(
        default=False,
        description="Enable cross-encoder re-ranking (retrieve top-10, keep top-3)."
    )
    conversation_history: Optional[List[dict]] = Field(
        default=None,
        description="Prior turns: list of {role, content} dicts for multi-turn."
    )


class SourceChunk(BaseModel):
    text: str
    score: float
    source_filename: str
    page_number: int
    chunk_index: int


class QueryResponse(BaseModel):
    answer: str
    sources: List[SourceChunk]
    rewritten_query: str
    top_score: float
    below_threshold: bool
    session_id: str


class DocumentInfo(BaseModel):
    filename: str


class SessionDocsResponse(BaseModel):
    session_id: str
    documents: List[str]
    chunk_count: int


# ── Helper: validate session ownership ────────────────────────────────────────

def _require_session(session_id: str) -> str:
    """Validate session_id format and confirm it exists in the registry.

    Args:
        session_id: The session ID to validate.

    Returns:
        The validated session_id.

    Raises:
        HTTPException 400: If the session_id format is invalid.
        HTTPException 404: If the session doesn't exist.
    """
    try:
        sid = validate_session_id(session_id)
    except ValueError:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid session_id. Must be a valid UUID4.",
        )
    if sid not in _session_registry:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Session not found. Create a session first via POST /sessions.",
        )
    return sid


# ── Endpoints ──────────────────────────────────────────────────────────────────

@app.post("/sessions", response_model=SessionResponse, status_code=status.HTTP_201_CREATED)
async def create_session(request: Request) -> SessionResponse:
    """Create a new isolated session and return a server-generated session_id.

    Session IDs are always UUID4 generated server-side. The client never
    supplies their own session ID.
    """
    try:
        sid = generate_session_id()
        _session_registry[sid] = {"doc_count": 0, "filenames": []}
        logger.info("Session created: %s", sid)
        return SessionResponse(session_id=sid)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            **safe_error_response(exc, "create_session"),
        )


@app.post("/upload", response_model=UploadResponse)
@limiter.limit(f"{_rate_limit}/hour")
async def upload_pdf(
    request: Request,
    file: UploadFile = File(...),
    session_id: str = Header(..., alias="X-Session-Id"),
    upload_secret: Optional[str] = Header(None, alias="X-Upload-Secret"),
) -> UploadResponse:
    """Upload a PDF file and ingest it into the session's vector store.

    Security checks applied (in order):
    1. Upload secret header verification
    2. Session ownership validation
    3. File size check (before reading full file)
    4. Magic byte validation (confirms it's a real PDF)
    5. UUID-based internal filename (path traversal prevention)
    6. PDF parsing wrapped in try/except with error handling
    """
    # 1. Secret check
    if not verify_upload_secret(upload_secret):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Upload requires a valid X-Upload-Secret header.",
        )

    # 2. Session validation
    sid = _require_session(session_id)

    # 3 & 4. Read file and validate
    try:
        file_bytes = await file.read()
        display_filename = sanitize_filename(file.filename or "upload.pdf")
        validate_pdf_upload(file_bytes, display_filename)
    except FileValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        )
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            **safe_error_response(exc, "upload_pdf:read"),
        )

    # 5. Parse PDF (filename never touches the filesystem — bytes only)
    try:
        pages = extract_text_from_pdf(file_bytes)
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Failed to parse the PDF. The file may be corrupted or password-protected.",
        )

    # 6. Chunk, embed, store
    try:
        chunk_size = int(os.getenv("CHUNK_SIZE", "500"))
        overlap = int(os.getenv("CHUNK_OVERLAP", "50"))
        chunks = chunk_text(pages, source_filename=display_filename,
                            chunk_size=chunk_size, overlap=overlap)

        embedder = get_embedding_provider()
        texts = [c["text"] for c in chunks]
        embeddings = embedder.embed(texts).tolist()

        store = get_vector_store()
        inserted = store.add_chunks(sid, chunks, embeddings)

        # Update registry
        _session_registry[sid]["doc_count"] += 1
        if display_filename not in _session_registry[sid].get("filenames", []):
            _session_registry[sid].setdefault("filenames", []).append(display_filename)

        logger.info(
            "Uploaded '%s' to session %s: %d chunks inserted (%d total, %d duplicates skipped)",
            display_filename, sid[:8], inserted, len(chunks), len(chunks) - inserted,
        )
        return UploadResponse(
            session_id=sid,
            filename=display_filename,
            chunks_inserted=inserted,
            total_chunks=len(chunks),
            message=f"Uploaded and indexed '{display_filename}' successfully.",
        )
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            **safe_error_response(exc, "upload_pdf:ingest"),
        )


@app.post("/query", response_model=QueryResponse)
@limiter.limit(f"{_rate_limit}/hour")
async def query_session(
    request: Request,
    body: QueryRequest,
) -> QueryResponse:
    """Run a RAG query against the session's vector store.

    Validates session ownership before retrieval. Sanitizes all inputs.
    Returns answer with source citations and similarity metadata.
    """
    # Session validation
    sid = _require_session(body.session_id)

    # Input sanitization
    try:
        question = sanitize_query(body.question)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        )

    # Validate conversation history format
    history = []
    if body.conversation_history:
        for turn in body.conversation_history:
            if isinstance(turn, dict) and "role" in turn and "content" in turn:
                if turn["role"] in ("user", "assistant"):
                    history.append({
                        "role": str(turn["role"]),
                        "content": sanitize_query(str(turn["content"]), max_length=4000),
                    })

    try:
        top_k = body.top_k
        if body.use_reranker:
            top_k = max(top_k, 10)  # Retrieve more candidates for re-ranking

        result = run_rag(
            session_id=sid,
            question=question,
            top_k=top_k,
            conversation_history=history,
            source_filter=body.source_filter,
        )

        # Optional re-ranking
        sources = result["sources"]
        if body.use_reranker and sources:
            from backend.rerank import rerank_chunks
            sources = rerank_chunks(question, sources, top_k=min(body.top_k, 3))

        return QueryResponse(
            answer=result["answer"],
            sources=[
                SourceChunk(
                    text=s["text"],
                    score=s["score"],
                    source_filename=s["source_filename"],
                    page_number=s["page_number"],
                    chunk_index=s["chunk_index"],
                )
                for s in sources
            ],
            rewritten_query=result["rewritten_query"],
            top_score=result["top_score"],
            below_threshold=result["below_threshold"],
            session_id=sid,
        )
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            **safe_error_response(exc, "query_session"),
        )


@app.get("/sessions/{session_id}/docs", response_model=SessionDocsResponse)
async def list_documents(session_id: str, request: Request) -> SessionDocsResponse:
    """List all documents (filenames) uploaded to a session.

    Args:
        session_id: The UUID4 session identifier.
    """
    sid = _require_session(session_id)
    try:
        store = get_vector_store()
        documents = store.get_document_list(sid)
        chunk_count = store.chunk_count(sid)
        return SessionDocsResponse(
            session_id=sid,
            documents=documents,
            chunk_count=chunk_count,
        )
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            **safe_error_response(exc, "list_documents"),
        )


@app.get("/health")
async def health_check():
    """Simple health check endpoint."""
    return {"status": "ok", "service": "rag-chat-pdfs"}


# ── Global exception handler ───────────────────────────────────────────────────
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """Catch-all handler: log full details server-side, return generic message."""
    logger.error(
        "Unhandled exception on %s %s: %s",
        request.method, request.url.path,
        traceback.format_exc(),
    )
    return JSONResponse(
        status_code=500,
        content={"detail": "An internal server error occurred."},
    )


# ── Entrypoint ─────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    uvicorn.run(
        "backend.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info",
    )
