"""Fixed-size token chunking with overlap for RAG ingestion pipeline.

Uses tiktoken for accurate token counting (cl100k_base encoding, compatible
with most modern LLMs). Attempts to split on sentence boundaries where possible
to avoid truncating mid-sentence.
"""

import hashlib
import re
import uuid
from typing import List, Dict, Union

import tiktoken

# Default encoder — cl100k_base is used by GPT-4, compatible with most LLMs
ENCODING_NAME = "cl100k_base"

# Sentence boundary pattern: split after . ! ? followed by whitespace or end
_SENTENCE_SPLIT_RE = re.compile(r'(?<=[.!?])\s+')


def _get_encoder() -> tiktoken.Encoding:
    """Return the tiktoken encoder (cached by tiktoken internally)."""
    return tiktoken.get_encoding(ENCODING_NAME)


def _count_tokens(text: str, encoder: tiktoken.Encoding) -> int:
    """Return the token count for a string.

    Args:
        text: The string to count tokens for.
        encoder: The tiktoken encoding to use.

    Returns:
        Integer token count.
    """
    return len(encoder.encode(text))


def _split_into_sentences(text: str) -> List[str]:
    """Split text into sentence-like fragments using punctuation heuristics.

    Args:
        text: Input text block.

    Returns:
        List of sentence strings.
    """
    # Split on sentence-ending punctuation followed by whitespace
    sentences = _SENTENCE_SPLIT_RE.split(text.strip())
    # Further split on newlines that weren't caught by punctuation
    result: List[str] = []
    for sent in sentences:
        lines = sent.splitlines()
        result.extend(line.strip() for line in lines if line.strip())
    return result


def _make_chunk_id(source_filename: str, chunk_index: int) -> str:
    """Generate a deterministic chunk ID from filename and index.

    Args:
        source_filename: Original filename of the source document.
        chunk_index: Zero-based index of this chunk.

    Returns:
        A short deterministic hex ID string.
    """
    raw = f"{source_filename}::{chunk_index}"
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


def _content_hash(text: str) -> str:
    """Generate a SHA-256 content hash for deduplication.

    Args:
        text: The chunk text.

    Returns:
        Hex string of the SHA-256 hash.
    """
    return hashlib.sha256(text.strip().encode()).hexdigest()


def chunk_text(
    pages: List[Dict[str, Union[int, str]]],
    source_filename: str,
    chunk_size: int = 500,
    overlap: int = 50,
) -> List[Dict[str, Union[str, int]]]:
    """Chunk a list of extracted PDF pages into fixed-size token windows with overlap.

    Attempts to respect sentence boundaries to avoid mid-sentence splits.
    Each chunk carries full provenance metadata for RAG citation.

    Args:
        pages: List of page dicts with keys "page_number" (int) and "text" (str),
               as returned by ``ingestion.extract_text_from_pdf()``.
        source_filename: The original filename of the PDF (used for metadata/citations).
        chunk_size: Target maximum token count per chunk. Default is 500.
        overlap: Number of tokens to overlap between consecutive chunks. Default is 50.

    Returns:
        List of chunk dicts, each containing:
        - "chunk_id" (str): Deterministic hex ID derived from filename + index.
        - "text" (str): The chunk text.
        - "source_filename" (str): Original PDF filename.
        - "page_number" (int): 1-indexed page where this chunk starts.
        - "chunk_index" (int): Zero-based sequential chunk index.
        - "token_count" (int): Actual token count for this chunk.
        - "content_hash" (str): SHA-256 hash of chunk text for deduplication.

    Raises:
        ValueError: If chunk_size <= overlap.
    """
    if chunk_size <= overlap:
        raise ValueError(
            f"chunk_size ({chunk_size}) must be greater than overlap ({overlap})."
        )

    encoder = _get_encoder()
    chunks: List[Dict[str, Union[str, int]]] = []

    # Build a flat list of (sentence, page_number) tuples across all pages
    sentences_with_pages: List[tuple[str, int]] = []
    for page in pages:
        page_num = int(page["page_number"])
        text = str(page.get("text", "")).strip()
        if not text:
            continue
        for sent in _split_into_sentences(text):
            if sent:
                sentences_with_pages.append((sent, page_num))

    if not sentences_with_pages:
        return []

    # Token-encode each sentence (with a trailing space for proper joining)
    sentence_tokens: List[List[int]] = [
        encoder.encode(sent + " ") for sent, _ in sentences_with_pages
    ]

    chunk_index = 0
    i = 0  # sentence pointer

    while i < len(sentences_with_pages):
        current_tokens: List[int] = []
        current_page = sentences_with_pages[i][1]
        j = i

        # Accumulate sentences until we hit chunk_size
        while j < len(sentences_with_pages):
            sent_toks = sentence_tokens[j]
            if current_tokens and len(current_tokens) + len(sent_toks) > chunk_size:
                break
            current_tokens.extend(sent_toks)
            j += 1

        if not current_tokens:
            # Single sentence exceeds chunk_size — include it anyway, truncated
            current_tokens = sentence_tokens[i][:chunk_size]
            j = i + 1

        chunk_text_str = encoder.decode(current_tokens).strip()

        if chunk_text_str:
            chunks.append({
                "chunk_id": _make_chunk_id(source_filename, chunk_index),
                "text": chunk_text_str,
                "source_filename": source_filename,
                "page_number": current_page,
                "chunk_index": chunk_index,
                "token_count": len(current_tokens),
                "content_hash": _content_hash(chunk_text_str),
            })
            chunk_index += 1

        # Advance pointer with overlap: step back by overlap tokens worth of sentences
        if j >= len(sentences_with_pages):
            break

        # Calculate how many sentences to back up to achieve token overlap
        overlap_tokens = 0
        back = j - 1
        while back >= i and overlap_tokens < overlap:
            overlap_tokens += len(sentence_tokens[back])
            back -= 1

        # The new start is after the back-stepped sentences
        i = max(back + 1, i + 1)

    return chunks
