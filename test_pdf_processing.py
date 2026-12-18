"""
test_pdf_processing.py
----------------------
Standalone test script to inspect PDF text extraction, cleaning, and chunking.
Allows you to inspect the generated chunks and understand chunk overlap visually.
"""

import os
from document_processor import DocumentProcessor

def run_pdf_test():
    pdf_path = os.path.join("data", "documents", "sample_academic_regulations.pdf")
    
    if not os.path.exists(pdf_path):
        print(f"[ERROR] Sample PDF not found at {pdf_path}")
        return

    print("==================================================")
    print("STEP 1: PDF TEXT EXTRACTION & CLEANING")
    print("==================================================")
    
    processor = DocumentProcessor(chunk_size=300, chunk_overlap=60)
    pages = processor.extract_text_from_pdf(pdf_path)

    for p in pages:
        print(f"\n--- [PAGE {p['page_number']}] ({p['source_file']}) ---")
        print(f"Extracted Character Count: {len(p['text'])}")
        print(f"Text Preview: {p['text'][:150]}...")

    print("\n==================================================")
    print("STEP 2: CHUNKING WITH OVERLAP (Size=300, Overlap=60)")
    print("==================================================")
    
    chunks = processor.process_pdf(pdf_path)
    print(f"\n[TOTAL CHUNKS GENERATED]: {len(chunks)}\n")

    for idx, chunk in enumerate(chunks, 1):
        print(f"+--- CHUNK #{idx} [File: {chunk.source_file} | Page: {chunk.page_number} | Length: {len(chunk.text)} chars]")
        print(f"| Text: \"{chunk.text}\"")
        print("+" + "-" * 60)

    print("\n[SUCCESS] PDF processing and chunking completed cleanly!")

if __name__ == "__main__":
    run_pdf_test()
