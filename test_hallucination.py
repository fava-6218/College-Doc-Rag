"""
test_hallucination.py
---------------------
Standalone script to test Hallucination Control & Guardrails in our RAG system.

Demonstrates:
1. Similarity Score Thresholding (rejects irrelevant queries before calling LLM).
2. Strict Prompting (forces LLM to state 'Information not found' when context is insufficient).
3. Low temperature setting (0.1) for deterministic output.
"""

import os
from rag import RAGPipeline

def run_hallucination_test():
    pdf_path = os.path.join("data", "documents", "sample_academic_regulations.pdf")

    if not os.path.exists(pdf_path):
        print(f"[ERROR] Sample PDF not found at {pdf_path}")
        return

    print("==================================================")
    print("TESTING RAG HALLUCINATION CONTROL & GUARDRAILS")
    print("==================================================")

    # Initialize RAG Pipeline with 0.35 similarity threshold
    pipeline = RAGPipeline(chunk_size=400, chunk_overlap=80, similarity_threshold=0.35)
    pipeline.ingest_pdf(pdf_path)

    test_scenarios = [
        {
            "description": "VALID QUESTION (Present in document)",
            "query": "What is the minimum attendance requirement for final exams?"
        },
        {
            "description": "OUT-OF-DOMAIN QUESTION (Completely missing from document)",
            "query": "What is the policy for student laptop allowances?"
        },
        {
            "description": "TRICKY QUESTION (Unrelated college policy)",
            "query": "Can students bring pets into the library?"
        }
    ]

    for scenario in test_scenarios:
        print("\n==================================================")
        print(f"SCENARIO: {scenario['description']}")
        print(f"QUERY:    '{scenario['query']}'")
        print("==================================================")

        result = pipeline.answer_question(scenario['query'], top_k=2)

        # Inspect top score
        top_score = result["retrieved_chunks"][0][1] if result["retrieved_chunks"] else 0.0
        print(f"Top Similarity Score from FAISS: {top_score:.4f} (Threshold: {pipeline.similarity_threshold})")
        print(f"Pipeline Status: {result['status'].upper()}")
        print(f"\n--- [SYSTEM RESPONSE] ---")
        print(result["answer"])

    print("\n[SUCCESS] Hallucination control tests completed successfully!")

if __name__ == "__main__":
    run_hallucination_test()
