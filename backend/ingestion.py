"""PDF Ingestion Module using pdfplumber.

Extracts page-by-page text from PDF files with error handling and sanitization.
"""

from pathlib import Path
from typing import List, Dict, Union, BinaryIO
import io
import logging

import pdfplumber

logger = logging.getLogger(__name__)


def extract_text_from_pdf(
    source: Union[str, Path, bytes, BinaryIO]
) -> List[Dict[str, Union[int, str]]]:
    """Extract page-by-page text from a PDF file path, bytes, or file stream.

    Args:

        source: Absolute path to PDF file, bytes buffer, or BinaryIO object.

    Returns:

        List of dictionaries, each containing:
        - "page_number" (int): 1-indexed page number.
        - "text" (str): Extracted text content of the page.

    Raises:
        ValueError: If source is invalid or empty.
        RuntimeError: If PDF processing fails.
    """
    if source is None:
        raise ValueError("PDF source cannot be None.")

    pages_content: List[Dict[str, Union[int, str]]] = []

    try:
        if isinstance(source, bytes):
            pdf_stream = io.BytesIO(source)
            pdf = pdfplumber.open(pdf_stream)
        elif isinstance(source, (str, Path)):
            pdf_path = Path(source)
            if not pdf_path.exists():
                raise FileNotFoundError(f"PDF file not found: {pdf_path}")
            pdf = pdfplumber.open(pdf_path)
        else:
            pdf = pdfplumber.open(source)

        with pdf:
            total_pages = len(pdf.pages)
            logger.info("Extracting text from PDF with %d pages", total_pages)

            for idx, page in enumerate(pdf.pages):
                page_num = idx + 1
                try:
                    raw_text = page.extract_text() or ""
                    # Clean and normalize whitespace while retaining paragraph breaks
                    cleaned_text = "\n".join(
                        line.strip() for line in raw_text.splitlines() if line.strip()
                    )
                    pages_content.append({
                        "page_number": page_num,
                        "text": cleaned_text
                    })
                except Exception as page_err:
                    logger.warning("Failed to extract page %d: %s", page_num, str(page_err))
                    pages_content.append({
                        "page_number": page_num,
                        "text": ""
                    })

    except Exception as err:
        logger.error("Failed to parse PDF file: %s", str(err))
        raise RuntimeError(f"Failed to parse PDF file: {str(err)}") from err

    return pages_content
