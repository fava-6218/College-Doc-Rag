"""
rag.py
------
Module Purpose:
The central pipeline orchestrator of the RAG system.
Connects Document Processing -> Embedding Generation -> FAISS Vector Store -> Context Retrieval -> Similarity Thresholding -> Prompt Construction -> LLM Generation -> Source Attribution.

Pipeline Stage: User Query -> Retrieve Context -> Similarity Check -> Build Prompt -> LLM API -> Grounded Answer
"""

import os
from dotenv import load_dotenv
from google import genai
from google.genai import types

from document_processor import DocumentProcessor, DocumentChunk
from embeddings import EmbeddingManager
from vector_store import FAISSVectorStore

# Load environment variables
load_dotenv()

class RAGPipeline:
    def __init__(self, chunk_size: int = 400, chunk_overlap: int = 80, similarity_threshold: float = 0.35):
        """
        Initializes Document Processor, Embedding Manager, FAISS Store, and Hallucination Control Threshold.
        :param similarity_threshold: Minimum cosine similarity score (0.0 to 1.0) required to consider a chunk relevant.
        """
        print("[RAGPipeline] Initializing pipeline components...")
        self.similarity_threshold = similarity_threshold
        self.processor = DocumentProcessor(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        self.embedding_manager = EmbeddingManager(model_name='all-MiniLM-L6-v2')
        self.vector_store = FAISSVectorStore(dimension=self.embedding_manager.get_embedding_dimension())
        
        # Initialize Gemini Client if API key is present
        api_key = os.getenv("GEMINI_API_KEY")
        if api_key and api_key != "your_actual_gemini_api_key_here":
            self.gemini_client = genai.Client(api_key=api_key)
            print("[RAGPipeline] Gemini LLM Client initialized successfully.")
        else:
            self.gemini_client = None
            print("[RAGPipeline] Warning: GEMINI_API_KEY not found in .env. LLM generation disabled.")

    def ingest_pdf(self, pdf_path: str) -> int:
        """Ingests a PDF file: PDF -> Extract & Chunk -> Generate Embeddings -> Index in FAISS."""
        print(f"\n[RAGPipeline] Starting ingestion for: {pdf_path}")
        chunks = self.processor.process_pdf(pdf_path)
        if not chunks:
            print("[RAGPipeline] Warning: No text chunks extracted from PDF.")
            return 0

        texts = [chunk.text for chunk in chunks]
        print(f"[RAGPipeline] Generating embeddings for {len(texts)} chunks...")
        vectors = self.embedding_manager.embed_documents(texts)
        self.vector_store.add_chunks(chunks, vectors)
        print(f"[RAGPipeline] Successfully indexed {len(chunks)} chunks in FAISS.")
        return len(chunks)

    def retrieve_context(self, query: str, top_k: int = 3) -> list[tuple[DocumentChunk, float]]:
        """Retrieves the Top-K most relevant chunks for a user query."""
        print(f"\n[RAGPipeline] Retrieving top {top_k} chunks for query: '{query}'")
        query_vector = self.embedding_manager.embed_text(query)
        results = self.vector_store.search(query_vector, top_k=top_k)
        return results

    def format_sources(self, retrieved_chunks: list[tuple[DocumentChunk, float]]) -> list[dict]:
        """Formats retrieved chunks into clean, user-facing source attribution metadata."""
        sources = []
        for chunk, score in retrieved_chunks:
            sources.append({
                "document_name": chunk.source_file,
                "page_number": chunk.page_number,
                "similarity_score": round(score, 4),
                "chunk_index": chunk.chunk_index,
                "excerpt": chunk.text
            })
        return sources

    def build_prompt(self, query: str, retrieved_chunks: list[tuple[DocumentChunk, float]]) -> str:
        """Constructs a strict, context-grounded prompt designed for hallucination control."""
        context_blocks = []
        for idx, (chunk, score) in enumerate(retrieved_chunks, 1):
            block = (
                f"--- CONTEXT SNIPPET #{idx} (Source File: {chunk.source_file}, Page: {chunk.page_number}) ---\n"
                f"{chunk.text}"
            )
            context_blocks.append(block)

        context_str = "\n\n".join(context_blocks)

        prompt = f"""You are a strict, factual college document assistant. Answer the user's question using ONLY the provided context snippets below.

STRICT RULES TO PREVENT HALLUCINATION:
1. Base your answer STRICTLY on the provided context snippets.
2. If the provided context snippets do NOT contain enough information to answer the question, state clearly and exactly: "Information not found in the uploaded documents."
3. Do NOT extrapolate, assume, or use any outside pre-trained knowledge.
4. Always cite the document name and page number when stating facts from the context.

CONTEXT SNIPPETS:
{context_str}

USER QUESTION:
{query}

ANSWER:"""
        return prompt

    def answer_question(self, query: str, top_k: int = 3) -> dict:
        """
        Executes full RAG workflow with similarity thresholding and hallucination control:
        Query -> Retrieve -> Threshold Check -> Build Prompt -> LLM Call -> Grounded Answer
        """
        retrieved_chunks = self.retrieve_context(query, top_k=top_k)

        # 1. Similarity Thresholding Guardrail
        # Check if the highest similarity score meets our minimum relevance threshold
        is_relevant = False
        if retrieved_chunks:
            top_score = retrieved_chunks[0][1]
            if top_score >= self.similarity_threshold:
                is_relevant = True

        if not is_relevant:
            print(f"[RAGPipeline Guardrail] Top score ({retrieved_chunks[0][1] if retrieved_chunks else 0:.4f}) below threshold ({self.similarity_threshold}). Refusing to answer to prevent hallucination.")
            return {
                "query": query,
                "answer": "Information not found in the uploaded documents.",
                "sources": [],
                "retrieved_chunks": retrieved_chunks,
                "prompt_used": "[Skipped LLM API Call due to low similarity threshold]",
                "status": "not_found"
            }

        # 2. Build Prompt Payload
        prompt = self.build_prompt(query, retrieved_chunks)
        sources = self.format_sources(retrieved_chunks)

        # 3. LLM API Call
        if self.gemini_client:
            try:
                response = self.gemini_client.models.generate_content(
                    model="gemini-3.6-flash",
                    contents=prompt,
                    config=types.GenerateContentConfig(temperature=0.1),  # Low temperature for precision
                )
                answer_text = response.text
            except Exception as e:
                answer_text = f"[ERROR] Failed to call Gemini API: {str(e)}"
        else:
            answer_text = (
                "[MOCK ANSWER - Add GEMINI_API_KEY to .env to see live LLM generation]\n"
                "According to sample_academic_regulations.pdf (Page 1), students must maintain a minimum of 75% attendance to take end-semester examinations."
            )

        return {
            "query": query,
            "answer": answer_text,
            "sources": sources,
            "retrieved_chunks": retrieved_chunks,
            "prompt_used": prompt,
            "status": "success"
        }

if __name__ == "__main__":
    pipeline = RAGPipeline()
    print("[rag.py] Module initialized successfully.")
