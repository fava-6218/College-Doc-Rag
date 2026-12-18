# 🎓 RAG College Document Intelligence Assistant

A lightweight, local-first Retrieval-Augmented Generation (RAG) system for querying college academic regulations, syllabi, and notices with strict source attribution.

## 🏗️ System Architecture

```text
[PDF Document]
      │
      ▼
[1. PDF Extraction (PyMuPDF)]
      │
      ▼
[2. Text Cleaning & Chunking]
      │
      ▼
[3. Sentence Transformers Embedding]
      │
      ▼
[4. FAISS Vector Indexing & Search]
      │
      ▼
[5. Context-Grounded Prompting]
      │
      ▼
[6. LLM Response + Source Pages]
```

## 📁 Directory Structure

```text
RAG_College_Assistant/
│
├── app.py                # Streamlit Web UI
├── rag.py                # RAG Orchestration Pipeline
├── document_processor.py # PDF Extraction & Text Chunking
├── embeddings.py         # Vector Embeddings Generator
├── vector_store.py       # FAISS Index & Metadata Management
├── requirements.txt      # Project Dependencies
├── README.md             # Documentation & Setup Guide
│
├── data/
│   └── documents/        # Stored PDF Documents
│
└── vector_store/         # Persisted FAISS Indices
```

## 🚀 Quick Setup

1. **Create Virtual Environment**:
   ```bash
   python -m venv venv
   venv\Scripts\activate  # On Windows
   ```

2. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Run Application**:
   ```bash
   streamlit run app.py
   ```
