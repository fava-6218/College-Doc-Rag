"""
document_processor.py
---------------------
Module Purpose:
1. Load PDF documents using PyMuPDF (fitz).
2. Extract text page-by-page along with metadata (source filename, page number).
3. Clean text (formatting whitespace, removing blank lines).
4. Chunk text into manageable segments with configurable chunk size and overlap.

Pipeline Stage: PDF -> Text Extraction -> Text Cleaning -> Chunking + Metadata
"""

import fitz  # PyMuPDF
import os
import re

class DocumentChunk:
    """Dataclass representing a processed text chunk with source metadata."""
    def __init__(self, text: str, source_file: str, page_number: int, chunk_index: int):
        self.text = text
        self.source_file = source_file
        self.page_number = page_number
        self.chunk_index = chunk_index

    def to_dict(self):
        return {
            "text": self.text,
            "source_file": self.source_file,
            "page_number": self.page_number,
            "chunk_index": self.chunk_index
        }

    def __repr__(self):
        return f"<DocumentChunk file='{self.source_file}' page={self.page_number} chunk={self.chunk_index} len={len(self.text)}>"


class DocumentProcessor:
    def __init__(self, chunk_size: int = 400, chunk_overlap: int = 80):
        """
        :param chunk_size: Target length of each chunk in characters.
        :param chunk_overlap: Overlap length in characters between adjacent chunks.
        """
        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be strictly smaller than chunk_size.")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def clean_text(self, text: str) -> str:
        """Removes duplicate whitespace, redundant linebreaks, and non-printable characters."""
        cleaned = re.sub(r'\s+', ' ', text)
        return cleaned.strip()

    def extract_text_from_pdf(self, pdf_path: str) -> list[dict]:
        """
        Extracts raw text page by page from a PDF file.
        Returns a list of dicts: [{'page_number': int, 'text': str, 'source_file': str}]
        """
        if not os.path.exists(pdf_path):
            raise FileNotFoundError(f"PDF file not found at path: {pdf_path}")

        file_name = os.path.basename(pdf_path)
        pages_data = []

        doc = fitz.open(pdf_path)
        for page_idx in range(len(doc)):
            page = doc[page_idx]
            raw_text = page.get_text("text")
            cleaned_text = self.clean_text(raw_text)
            
            if cleaned_text:
                pages_data.append({
                    "source_file": file_name,
                    "page_number": page_idx + 1,  # 1-indexed page number
                    "text": cleaned_text
                })

        doc.close()
        return pages_data

    def chunk_text(self, text: str, source_file: str, page_number: int) -> list[DocumentChunk]:
        """
        Splits a single page's text into overlapping chunks using sliding window.
        Preserves page number and source filename for each chunk.
        """
        chunks = []
        if not text:
            return chunks

        start = 0
        text_length = len(text)
        chunk_idx = 0

        while start < text_length:
            end = start + self.chunk_size
            chunk_str = text[start:end]

            # Adjust chunk boundary to last space character to avoid splitting words
            if end < text_length:
                last_space = chunk_str.rfind(' ')
                if last_space > self.chunk_size // 2:
                    end = start + last_space
                    chunk_str = text[start:end]

            chunk_obj = DocumentChunk(
                text=chunk_str.strip(),
                source_file=source_file,
                page_number=page_number,
                chunk_index=chunk_idx
            )
            chunks.append(chunk_obj)
            chunk_idx += 1

            # Advance sliding window by (chunk_size - chunk_overlap)
            step = len(chunk_str) - self.chunk_overlap
            if step <= 0:
                step = self.chunk_size
            start += step

        return chunks

    def process_pdf(self, pdf_path: str) -> list[DocumentChunk]:
        """
        Full processing pipeline for a PDF file:
        PDF -> Page Extraction -> Cleaning -> Chunking with Metadata
        """
        pages = self.extract_text_from_pdf(pdf_path)
        all_chunks = []
        for page_info in pages:
            page_chunks = self.chunk_text(
                text=page_info["text"],
                source_file=page_info["source_file"],
                page_number=page_info["page_number"]
            )
            all_chunks.extend(page_chunks)
        return all_chunks

if __name__ == "__main__":
    processor = DocumentProcessor()
    sample_pdf = os.path.join("data", "documents", "sample_academic_regulations.pdf")
    if os.path.exists(sample_pdf):
        chunks = processor.process_pdf(sample_pdf)
        print(f"[Self-Test] Processed {sample_pdf}: Generated {len(chunks)} chunks.")
        for c in chunks:
            print(f"  - {c}")
