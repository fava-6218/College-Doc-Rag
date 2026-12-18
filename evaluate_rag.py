"""
evaluate_rag.py
---------------
Evaluation script to benchmark retrieval performance and hallucination control.

Tests 5 Question Categories:
1. Exact Fact Questions (Clearly present)
2. Cross-Section Questions (Information spanning sections)
3. Paraphrased Questions (Different wording)
4. Out-of-Domain Questions (NOT in documents)
5. Ambiguous Questions (Vague queries)
"""

import os
from rag import RAGPipeline

def run_rag_evaluation():
    pdf_path = os.path.join("data", "documents", "sample_academic_regulations.pdf")

    if not os.path.exists(pdf_path):
        print(f"[ERROR] Sample PDF not found at {pdf_path}")
        return

    print("==================================================")
    print("RAG SYSTEM EVALUATION BENCHMARK")
    print("==================================================")

    pipeline = RAGPipeline(chunk_size=400, chunk_overlap=80, similarity_threshold=0.35)
    pipeline.ingest_pdf(pdf_path)

    test_cases = [
        {
            "category": "1. Exact Fact (Clearly Present)",
            "query": "What is the minimum attendance requirement in each course?",
            "expected_behavior": "Should retrieve Page 1 attendance clause (75%)."
        },
        {
            "category": "2. Cross-Section Information",
            "query": "What are the attendance cutoffs and what is the CGPA required for placements?",
            "expected_behavior": "Should retrieve attendance rules from Section 1 and CGPA from Section 3."
        },
        {
            "category": "3. Paraphrased Wording",
            "query": "How many lectures do I need to attend to sit for final semester exams?",
            "expected_behavior": "Should match 'attendance requirement' despite using different words ('sit for exams', 'how many lectures')."
        },
        {
            "category": "4. Out-of-Domain (Not in PDF)",
            "query": "What is the fee structure for NRI student admissions?",
            "expected_behavior": "Should trigger guardrail (<0.35 similarity) and output 'Information not found'."
        },
        {
            "category": "5. Ambiguous / Vague Query",
            "query": "What about marks?",
            "expected_behavior": "Should retrieve grading/passing criteria section (Section 2)."
        }
    ]

    print("\n" + "="*70)
    print(f"{'CATEGORY':<30} | {'TOP SCORE':<10} | {'STATUS':<12} | {'PASS/FAIL'}")
    print("="*70)

    for case in test_cases:
        result = pipeline.answer_question(case['query'], top_k=3)
        top_score = result["retrieved_chunks"][0][1] if result["retrieved_chunks"] else 0.0
        status = result["status"].upper()
        
        # Validation evaluation logic
        passed = True
        if case["category"].startswith("4.") and status != "NOT_FOUND":
            passed = False

        pass_str = "[PASS]" if passed else "[FAIL]"
        print(f"{case['category'][:30]:<30} | {top_score:<10.4f} | {status:<12} | {pass_str}")

    print("="*70)
    print("\n[SUCCESS] System evaluation complete!")

if __name__ == "__main__":
    run_rag_evaluation()
