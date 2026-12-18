"""
test_faiss.py
-------------
A standalone script to demonstrate FAISS vector indexing and similarity search.

Demonstrates:
1. Creating a FAISS Index (IndexFlatIP for cosine similarity with normalized vectors).
2. Adding 384-dimensional vectors to FAISS.
3. Performing Top-K similarity search given a query vector.
4. Mapping returned integer indices back to document text.
"""

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

def run_faiss_experiment():
    print("[INFO] Loading embedding model 'all-MiniLM-L6-v2'...")
    model = SentenceTransformer('all-MiniLM-L6-v2')
    dimension = model.get_sentence_embedding_dimension()  # 384

    # Sample Document Chunks
    documents = [
        "Students must maintain a minimum of 75% attendance to take final exams.",
        "Shortage of attendance up to 10% can be condoned by the Principal on medical grounds.",
        "To pass a course, a student must obtain a minimum of 40% marks in end-semester exams.",
        "The institution follows a 10-point letter grading system from O to F.",
        "Campus placement drives require a minimum CGPA of 6.5 with zero active backlogs."
    ]

    print(f"\n[STEP 1] Generating embeddings for {len(documents)} document chunks...")
    doc_vectors = model.encode(documents, convert_to_numpy=True).astype(np.float32)

    # Normalize vectors to unit length so Inner Product (IP) equals Cosine Similarity
    faiss.normalize_L2(doc_vectors)

    print(f"[STEP 2] Initializing FAISS Index (IndexFlatIP, Dimension={dimension})...")
    # IndexFlatIP = Flat (Brute-force exact search) + IP (Inner Product)
    index = faiss.IndexFlatIP(dimension)

    print(f"[STEP 3] Adding {len(doc_vectors)} vectors to FAISS index...")
    index.add(doc_vectors)
    print(f"FAISS Index Total Vector Count: {index.ntotal}")

    # Query Search
    query = "What is the attendance percentage required for exams?"
    print(f"\n[STEP 4] Searching query: '{query}'")
    
    # 1. Embed query
    query_vector = model.encode([query], convert_to_numpy=True).astype(np.float32)
    faiss.normalize_L2(query_vector)

    # 2. Perform FAISS Top-K Search (Top-K = 2)
    top_k = 2
    scores, indices = index.search(query_vector, k=top_k)

    print(f"\n--- [FAISS TOP-{top_k} SEARCH RESULTS] ---")
    for rank in range(top_k):
        doc_idx = indices[0][rank]
        similarity_score = scores[0][rank]
        matched_text = documents[doc_idx]
        print(f"Rank {rank + 1}: [Similarity Score: {similarity_score:.4f} | Index: {doc_idx}]")
        print(f"  Text: \"{matched_text}\"\n")

    print("[SUCCESS] FAISS similarity search experiment completed cleanly!")

if __name__ == "__main__":
    run_faiss_experiment()
