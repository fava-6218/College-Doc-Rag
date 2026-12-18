"""
test_rag_pipeline.py
---------------------
Standalone script to test the complete end-to-end RAG pipeline.

Demonstrates:
1. PDF Ingestion (PDF -> Chunks -> 384-D Vectors -> FAISS Index)
2. Context Retrieval (Query Embedding -> FAISS Top-K Search)
3. Inspecting retrieved chunks BEFORE calling LLM
4. Grounded Answer Generation
"""

import os
from rag import RAGPipeline

def run_rag_pipeline_test():
    pdf_path = os.path.join("data", "documents", "sample_academic_regulations.pdf")

    if not os.path.exists(pdf_path):
        print(f"[ERROR] Sample PDF not found at {pdf_path}")
        return

    print("==================================================")
    print("STEP 1: INGESTING PDF INTO RAG PIPELINE")
    print("==================================================")
    
    pipeline = RAGPipeline(chunk_size=400, chunk_overlap=80)
    indexed_count = pipeline.ingest_pdf(pdf_path)
    print(f"[SUCCESS] Indexed {indexed_count} chunks into FAISS vector index.")

    test_queries = [
        "What is the minimum attendance requirement for final examinations?",
        "What is the policy for hostel fee refunds?"
    ]

    for q_idx, query in enumerate(test_queries, 1):
        print("\n==================================================")
        print(f"QUERY #{q_idx}: '{query}'")
        print("==================================================")

        # Execute RAG query
        result = pipeline.answer_question(query, top_k=2)

        # 1. INSPECT RETRIEVED CHUNKS FIRST
        print("\n--- [1. RETRIEVED CHUNKS FROM FAISS] ---")
        for rank, (chunk, score) in enumerate(result["retrieved_chunks"], 1):
            print(f"Rank {rank}: [Similarity: {score:.4f} | File: {chunk.source_file} | Page: {chunk.page_number}]")
            print(f"  Snippet: \"{chunk.text}\"\n")

        # 2. INSPECT FINAL ANSWER
        print("--- [2. GENERATED LLM ANSWER] ---")
        print(result["answer"])
        print("--------------------------------------------------")

    print("\n[SUCCESS] End-to-end RAG pipeline test completed successfully!")

if __name__ == "__main__":
    run_rag_pipeline_test()
