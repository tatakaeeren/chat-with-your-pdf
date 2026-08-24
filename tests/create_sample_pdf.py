"""Utility to create a sample PDF file for testing ingestion and RAG pipeline."""

import os
from pathlib import Path

def generate_sample_pdf(output_path: str = "sample_notes.pdf") -> str:
    """Generates a clean PDF file with multi-page note contents."""
    
    # We build a valid minimal PDF 1.4 document from raw PDF structure
    # Page 1 content
    content1 = (
        "BT\n"
        "/F1 12 Tf\n"
        "50 750 Td\n"
        "(Chapter 1: Artificial Intelligence and Machine Learning) Tj\n"
        "0 -20 Td\n"
        "(Artificial Intelligence (AI) refers to the simulation of human intelligence in machines.) Tj\n"
        "0 -20 Td\n"
        "(Machine learning is a subset of AI that allows systems to learn from data.) Tj\n"
        "0 -20 Td\n"
        "(Supervised learning uses labeled datasets to train algorithms to classify data or predict outcomes.) Tj\n"
        "ET"
    )
    
    # Page 2 content
    content2 = (
        "BT\n"
        "/F1 12 Tf\n"
        "50 750 Td\n"
        "(Chapter 2: Retrieval-Augmented Generation) Tj\n"
        "0 -20 Td\n"
        "(Retrieval-Augmented Generation (RAG) enhances Large Language Models by grounding them on external data.) Tj\n"
        "0 -20 Td\n"
        "(Vector embeddings represent text as dense numerical vectors in a high-dimensional space.) Tj\n"
        "0 -20 Td\n"
        "(Cosine similarity is used to find the most relevant chunks of document context for a user query.) Tj\n"
        "ET"
    )

    pdf_template = f"""%PDF-1.4
1 0 obj
<< /Type /Catalog /Pages 2 0 R >>
endobj
2 0 obj
<< /Type /Pages /Kids [3 0 R 5 0 R] /Count 2 >>
endobj
3 0 obj
<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 7 0 R >> >> >>
endobj
4 0 obj
<< /Length {len(content1)} >>
stream
{content1}
endstream
endobj
5 0 obj
<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 6 0 R /Resources << /Font << /F1 7 0 R >> >> >>
endobj
6 0 obj
<< /Length {len(content2)} >>
stream
{content2}
endstream
endobj
7 0 obj
<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>
endobj
xref
0 8
0000000000 65535 f 
0000000009 00000 n 
0000000058 00000 n 
0000000115 00000 n 
0000000236 00000 n 
0000000300 00000 n 
0000000421 00000 n 
0000000485 00000 n 
trailer
<< /Size 8 /Root 1 0 R >>
startxref
554
%%EOF"""

    out_file = Path(output_path)
    out_file.write_bytes(pdf_template.encode('latin1'))
    return str(out_file.resolve())

if __name__ == "__main__":
    path = generate_sample_pdf()
    print(f"Generated sample PDF at: {path}")
