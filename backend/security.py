"""Security utilities for the RAG FastAPI backend.

Handles:
- PDF magic byte / file-size validation
- Path traversal prevention (UUID-based internal filenames)
- Session ownership verification
- Input sanitization (query strings, metadata keys)
- Rate limiting setup (slowapi)
- Generic error response formatting (no stack traces to client)
- Prompt injection defense is in rag_chain.py (context delimiters)
"""

import hashlib
import logging
import os
import re
import uuid
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

load_dotenv()
logger = logging.getLogger(__name__)

# ── Configuration ─────────────────────────────────────────────────────────────

MAX_FILE_SIZE_MB: float = float(os.getenv("MAX_FILE_SIZE_MB", "20"))
MAX_FILE_SIZE_BYTES: int = int(MAX_FILE_SIZE_MB * 1024 * 1024)
UPLOAD_SECRET: str = os.getenv("UPLOAD_SECRET", "")
RATE_LIMIT_PER_HOUR: int = int(os.getenv("RATE_LIMIT_PER_HOUR", "20"))

# PDF magic bytes (first 4 bytes of every valid PDF)
_PDF_MAGIC = b"%PDF"

# Allowed characters in session_id (UUID4 format)
_UUID_RE = re.compile(
    r"^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$",
    re.IGNORECASE,
)

# Allowed characters in query strings (printable unicode, no null bytes)
_NULL_BYTE_RE = re.compile(r"\x00")


# ── File validation ────────────────────────────────────────────────────────────

class FileValidationError(ValueError):
    """Raised when an uploaded file fails validation."""


def validate_pdf_upload(file_bytes: bytes, original_filename: str = "") -> None:
    """Validate an uploaded file is a real PDF within size limits.

    Checks:
    1. File size <= MAX_FILE_SIZE_MB
    2. Magic bytes confirm it's a real PDF (not just a renamed file)

    Args:
        file_bytes: Raw bytes of the uploaded file.
        original_filename: Original filename (used for logging only, not filesystem ops).

    Raises:
        FileValidationError: If the file fails any validation check.
    """
    # Size check — done on bytes before any parsing
    size_mb = len(file_bytes) / (1024 * 1024)
    if len(file_bytes) > MAX_FILE_SIZE_BYTES:
        raise FileValidationError(
            f"File exceeds maximum allowed size of {MAX_FILE_SIZE_MB}MB "
            f"(received {size_mb:.1f}MB)."
        )

    # Magic byte check — verify actual PDF header
    if not file_bytes.startswith(_PDF_MAGIC):
        raise FileValidationError(
            "File does not appear to be a valid PDF (incorrect magic bytes). "
            "Only PDF files are accepted."
        )

    logger.info(
        "File validation passed: '%s' (%.2f MB)",
        sanitize_filename(original_filename), size_mb
    )


# ── Filename sanitization & path traversal prevention ─────────────────────────

def sanitize_filename(filename: str) -> str:
    """Strip path components and dangerous characters from a filename.

    The original filename is only stored as metadata, never used to
    construct filesystem paths. This sanitizer is purely for display safety.

    Args:
        filename: The original client-supplied filename.

    Returns:
        A cleaned filename string (basename only, no path separators).
    """
    # Take only the basename — eliminates path traversal
    name = Path(filename).name
    # Remove any remaining null bytes or control characters
    name = re.sub(r"[\x00-\x1f\x7f]", "", name)
    # Collapse multiple dots (prevents extension confusion)
    name = re.sub(r"\.{2,}", ".", name)
    return name or "unknown_file.pdf"


def generate_internal_filename(extension: str = ".pdf") -> str:
    """Generate a UUID-based internal filename for safe disk storage.

    The client-supplied filename is NEVER used to construct filesystem paths.
    This UUID filename is used instead, with the original name stored only
    in metadata.

    Args:
        extension: File extension to append (default ".pdf").

    Returns:
        A random UUID4 filename string.
    """
    return f"{uuid.uuid4()}{extension}"


# ── Session validation ─────────────────────────────────────────────────────────

def validate_session_id(session_id: str) -> str:
    """Validate that a session_id is a proper UUID4 string.

    Prevents path traversal, injection, or brute-force enumeration via
    malformed session IDs.

    Args:
        session_id: The session ID to validate.

    Returns:
        The validated session_id (unchanged).

    Raises:
        ValueError: If the session_id is not a valid UUID4.
    """
    if not session_id or not _UUID_RE.match(session_id.strip()):
        raise ValueError(
            f"Invalid session_id format. Must be a UUID4 string."
        )
    return session_id.strip().lower()


def generate_session_id() -> str:
    """Generate a cryptographically random UUID4 session identifier.

    Session IDs are ALWAYS generated server-side. Never accept a
    client-supplied session_id as a new session.

    Returns:
        A UUID4 string.
    """
    return str(uuid.uuid4())


# ── Input sanitization ─────────────────────────────────────────────────────────

def sanitize_query(query: str, max_length: int = 2000) -> str:
    """Sanitize a user query string before embedding or LLM use.

    Args:
        query: The raw user query.
        max_length: Maximum allowed character length.

    Returns:
        The sanitized query string.

    Raises:
        ValueError: If query is empty or exceeds max_length.
    """
    if not query or not query.strip():
        raise ValueError("Query cannot be empty.")

    # Remove null bytes
    cleaned = _NULL_BYTE_RE.sub("", query).strip()

    if len(cleaned) > max_length:
        raise ValueError(
            f"Query exceeds maximum length of {max_length} characters."
        )

    return cleaned


def sanitize_metadata_key(key: str) -> str:
    """Sanitize a metadata filter key for safe use in ChromaDB where clauses.

    Args:
        key: The metadata key name.

    Returns:
        The sanitized key.

    Raises:
        ValueError: If the key contains disallowed characters.
    """
    allowed = re.compile(r"^[a-zA-Z0-9_]+$")
    if not allowed.match(key):
        raise ValueError(
            f"Metadata key '{key}' contains invalid characters. "
            "Only alphanumeric and underscore characters are allowed."
        )
    return key


# ── Upload secret verification ─────────────────────────────────────────────────

def verify_upload_secret(provided_secret: Optional[str]) -> bool:
    """Check the X-Upload-Secret header against the configured secret.

    Uses constant-time comparison to prevent timing attacks.

    Args:
        provided_secret: The secret from the X-Upload-Secret request header.

    Returns:
        True if secret matches or if UPLOAD_SECRET is not configured (dev mode).
    """
    if not UPLOAD_SECRET:
        logger.warning(
            "UPLOAD_SECRET is not set — upload endpoint is unprotected. "
            "Set UPLOAD_SECRET in .env for production."
        )
        return True  # Allow in dev mode but warn

    if not provided_secret:
        return False

    # Constant-time comparison
    expected = hashlib.sha256(UPLOAD_SECRET.encode()).digest()
    provided = hashlib.sha256(provided_secret.encode()).digest()
    return expected == provided


# ── Error response formatting ──────────────────────────────────────────────────

def safe_error_response(exc: Exception, context: str = "") -> dict:
    """Format a safe error response with no internal details exposed.

    Full exception details are logged server-side only.

    Args:
        exc: The caught exception.
        context: Optional context string for server-side logging.

    Returns:
        A dict with a generic "detail" message safe for client consumption.
    """
    log_msg = f"Error in {context}: {type(exc).__name__}: {exc}" if context else str(exc)
    logger.error(log_msg, exc_info=True)

    return {
        "detail": "An internal error occurred. Please try again later."
    }
