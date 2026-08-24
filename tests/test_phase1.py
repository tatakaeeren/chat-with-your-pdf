"""Sanity test script for Phase 1: PDF Ingestion."""

import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from backend.ingestion import extract_text_from_pdf
from tests.create_sample_pdf import generate_sample_pdf


def main():
    print("--- Running Phase 1 Ingestion Test ---")
    pdf_path = generate_sample_pdf("tests/test_notes.pdf")
    print(f"Sample PDF created at: {pdf_path}")

    extracted_pages = extract_text_from_pdf(pdf_path)
    print(f"\nExtracted {len(extracted_pages)} pages:")
    for page in extracted_pages:
        print(f"\n--- Page {page['page_number']} ---")
        print(page['text'])

    assert len(extracted_pages) == 2, f"Expected 2 pages, got {len(extracted_pages)}"
    assert "Artificial Intelligence" in extracted_pages[0]['text']
    assert "Retrieval-Augmented Generation" in extracted_pages[1]['text']
    print("\nPhase 1 Ingestion Test PASSED successfully!")


if __name__ == "__main__":
    main()
