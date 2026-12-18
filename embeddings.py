"""
embeddings.py
-------------
Module Purpose:
Provides a clean, reusable EmbeddingManager class using Sentence Transformers.
Converts text strings or lists of text chunks into numerical vector embeddings.

Pipeline Stage: Text Chunks / User Query -> Embedding Model -> 384-D Numerical Vectors
"""

from sentence_transformers import SentenceTransformer
import numpy as np

class EmbeddingManager:
    def __init__(self, model_name: str = 'all-MiniLM-L6-v2'):
        """
        Initializes the SentenceTransformer model.
        Default model 'all-MiniLM-L6-v2' maps sentences to a 384-dimensional dense vector space.
        """
        self.model_name = model_name
        print(f"[EmbeddingManager] Loading model '{self.model_name}'...")
        self.model = SentenceTransformer(model_name)
        print(f"[EmbeddingManager] Model loaded successfully.")

    def get_embedding_dimension(self) -> int:
        """Returns the dimensionality of the generated vectors (384 for MiniLM)."""
        return self.model.get_sentence_embedding_dimension()

    def embed_text(self, text: str) -> np.ndarray:
        """Converts a single text string into a 1D float32 numpy vector."""
        embedding = self.model.encode(text, convert_to_numpy=True)
        return embedding.astype(np.float32)

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        """
        Converts a list of text strings (chunks) into a 2D numpy array of shape (N, D).
        Required for batch indexing in FAISS.
        """
        if not texts:
            return np.empty((0, self.get_embedding_dimension()), dtype=np.float32)
        
        embeddings = self.model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
        return embeddings.astype(np.float32)

if __name__ == "__main__":
    # Self-test when running this script directly
    manager = EmbeddingManager()
    sample_text = "What is the attendance policy?"
    vec = manager.embed_text(sample_text)
    print(f"[Self-Test] Text: '{sample_text}'")
    print(f"[Self-Test] Embedding Dimension: {manager.get_embedding_dimension()}")
    print(f"[Self-Test] Generated Vector Shape: {vec.shape}")
    print("[embeddings.py] Self-test complete.")
