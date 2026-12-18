"""
test_embeddings.py
------------------
A small experiment script to demonstrate text embeddings and cosine similarity.

Demonstrates:
1. Converting sentences into high-dimensional numerical vectors (384 float values).
2. Comparing semantic similarity between sentences with different wording.
3. Demonstrating that sentence structure changes do NOT break semantic search.
"""

from sentence_transformers import SentenceTransformer
import numpy as np

def cosine_similarity(v1, v2):
    """
    Computes the cosine similarity between two 1D numpy arrays (vectors).
    Formula: (v1 . v2) / (||v1|| * ||v2||)
    Returns a score between -1.0 and 1.0 (1.0 means identical direction/meaning).
    """
    dot_product = np.dot(v1, v2)
    norm_v1 = np.linalg.norm(v1)
    norm_v2 = np.linalg.norm(v2)
    return dot_product / (norm_v1 * norm_v2)

def run_embedding_experiment():
    print("[INFO] Loading embedding model 'all-MiniLM-L6-v2'...")
    # Load model (downloads light model on first run ~90MB)
    model = SentenceTransformer('all-MiniLM-L6-v2')
    print("[INFO] Model loaded successfully.")

    # 3 Example Sentences
    sentence_1 = "Students need 75% attendance to appear for exams."
    sentence_2 = "The minimum attendance requirement for final examinations is 75 percent."
    sentence_3 = "The college cafeteria serves lunch from 12 PM to 2 PM."

    print("\n--- [INPUT SENTENCES] ---")
    print(f"S1: '{sentence_1}'")
    print(f"S2: '{sentence_2}' (Semantically identical to S1, different wording)")
    print(f"S3: '{sentence_3}' (Completely unrelated topic)")

    # Generate Embeddings (Vectors)
    vectors = model.encode([sentence_1, sentence_2, sentence_3])

    print("\n--- [EMBEDDING PROPERTIES] ---")
    print(f"Vector Type: {type(vectors[0])}")
    print(f"Vector Shape (Dimensions): {vectors[0].shape}")
    print(f"First 5 numbers of S1 vector: {np.round(vectors[0][:5], 4)}")

    # Calculate Cosine Similarities
    sim_1_2 = cosine_similarity(vectors[0], vectors[1])
    sim_1_3 = cosine_similarity(vectors[0], vectors[2])

    print("\n--- [COSINE SIMILARITY RESULTS] ---")
    print(f"Similarity (S1 vs S2 - Same Meaning): {sim_1_2:.4f} (High Similarity)")
    print(f"Similarity (S1 vs S3 - Unrelated):     {sim_1_3:.4f} (Low Similarity)")

    print("\n--- [CONCLUSION] ---")
    if sim_1_2 > sim_1_3:
        print("[SUCCESS] Vector embeddings successfully captured semantic meaning!")
        print("Sentence 1 and Sentence 2 are mathematically much closer than Sentence 1 and Sentence 3.")

if __name__ == "__main__":
    run_embedding_experiment()
