"""
vector_store.py
---------------
Module Purpose:
Manages the FAISS vector index and associated chunk metadata.
Supports vector indexing, local disk persistence (saving/loading), and Top-K similarity searching.

Pipeline Stage: Document Vectors -> FAISS Indexing -> Similarity Search -> Top-K Chunks
"""

import faiss
import numpy as np
import os
import pickle
from document_processor import DocumentChunk

class FAISSVectorStore:
    def __init__(self, dimension: int = 384):
        """
        Initializes a FAISS IndexFlatIP (Inner Product) for cosine similarity.
        :param dimension: Dimensionality of vectors (384 for sentence-transformers/all-MiniLM-L6-v2).
        """
        self.dimension = dimension
        self.index = faiss.IndexFlatIP(dimension)
        self.chunks: list[DocumentChunk] = []

    def add_chunks(self, chunks: list[DocumentChunk], vectors: np.ndarray):
        """
        Adds vectors and their corresponding DocumentChunk metadata objects to the store.
        Normalizes vectors L2 to ensure inner product equals cosine similarity.
        """
        if len(chunks) != len(vectors):
            raise ValueError(f"Chunk count ({len(chunks)}) does not match vector count ({len(vectors)})")
        
        if len(chunks) == 0:
            return

        # Ensure float32 format for FAISS
        vectors = vectors.astype(np.float32)

        # Normalize vectors for Cosine Similarity
        faiss.normalize_L2(vectors)

        # Add to FAISS index and local metadata list
        self.index.add(vectors)
        self.chunks.extend(chunks)
        print(f"[FAISSVectorStore] Added {len(chunks)} chunks. Total indexed: {self.index.ntotal}")

    def search(self, query_vector: np.ndarray, top_k: int = 3) -> list[tuple[DocumentChunk, float]]:
        """
        Performs Top-K similarity search for a query vector.
        Returns a list of tuples: [(DocumentChunk, similarity_score), ...]
        """
        if self.index.ntotal == 0:
            print("[FAISSVectorStore] Index is empty. No results found.")
            return []

        # Ensure shape (1, dimension) and float32 type
        query_vector = np.array([query_vector]).astype(np.float32)
        faiss.normalize_L2(query_vector)

        k = min(top_k, self.index.ntotal)
        scores, indices = self.index.search(query_vector, k=k)

        results = []
        for rank in range(k):
            idx = indices[0][rank]
            score = float(scores[0][rank])
            if idx != -1 and idx < len(self.chunks):
                results.append((self.chunks[idx], score))

        return results

    def save(self, folder_path: str = "vector_store", prefix: str = "index"):
        """Saves FAISS index binary and metadata pickle file to disk."""
        os.makedirs(folder_path, exist_ok=True)
        index_path = os.path.join(folder_path, f"{prefix}.faiss")
        meta_path = os.path.join(folder_path, f"{prefix}.pkl")

        faiss.write_index(self.index, index_path)
        with open(meta_path, "wb") as f:
            pickle.dump(self.chunks, f)

        print(f"[FAISSVectorStore] Index saved to {index_path}")
        print(f"[FAISSVectorStore] Metadata saved to {meta_path}")

    def load(self, folder_path: str = "vector_store", prefix: str = "index") -> bool:
        """Loads FAISS index binary and metadata pickle file from disk."""
        index_path = os.path.join(folder_path, f"{prefix}.faiss")
        meta_path = os.path.join(folder_path, f"{prefix}.pkl")

        if not os.path.exists(index_path) or not os.path.exists(meta_path):
            print(f"[FAISSVectorStore] Index or metadata file not found at {folder_path}.")
            return False

        self.index = faiss.read_index(index_path)
        with open(meta_path, "rb") as f:
            self.chunks = pickle.load(f)

        print(f"[FAISSVectorStore] Loaded index with {self.index.ntotal} vectors from {folder_path}")
        return True

if __name__ == "__main__":
    store = FAISSVectorStore(dimension=384)
    print(f"[Self-Test] FAISS Vector Store initialized. Dimension: {store.dimension}")
