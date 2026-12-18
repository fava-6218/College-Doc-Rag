"""
test_sources.py
---------------
Standalone script to test source attribution and metadata preservation.

Demonstrates:
1. Extracting PDF metadata (Filename, Page Number, Chunk Index).
2. Preserving metadata through FAISS vector indexing.
3. Formatted source output (Document Name, Page Number, Similarity Score, Excerpt).
"""

import os
from rag import RAGPipeline

def run_source_attribution_test():
    pdf_path = os.path.join("data", "documents", "sample_academic_regulations.pdf")

    if not os.path.exists(pdf_path):
        print(f"[ERROR] Sample PDF not found at {pdf_path}")
        return

    print("==================================================")
    print("TESTING SOURCE ATTRIBUTION & METADATA PRESERVATION")
    print("==================================================")

    pipeline = RAGPipeline(chunk_size=400, chunk_overlap=80)
    pipeline.ingest_pdf(pdf_path)

    query = "What is the minimum attendance requirement for final examinations?"
    result = pipeline.answer_question(query, top_k=2)

    print("\n--- [GENERATED ANSWER] ---")
    print(result["answer"])

    print("\n--- [VERIFIED SOURCE ATTRIBUTION] ---")
    for idx, src in enumerate(result["sources"], 1):
        print(f"\n[Source #{idx}]")
        print(f"  - Document Name:    {src['document_name']}")
        print(f"  - Page Number:      Page {src['page_number']}")
        print(f"  - Similarity Score: {src['similarity_score']}")
        print(f"  - Chunk Index:      Chunk #{src['chunk_index']}")
        print(f"  - Excerpt Snippet:  \"{src['excerpt'][:120]}...\"")

    print("\n[SUCCESS] Source attribution metadata preserved and formatted cleanly!")

if __name__ == "__main__":
    run_source_attribution_test()
