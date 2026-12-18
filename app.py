"""
app.py
------
Streamlit Web User Interface for the RAG College Document Intelligence Assistant.

Features:
- PDF Upload & Processing (Single & Multiple PDFs)
- Natural Language Question Answering
- Interactive Source & Page Attribution Display
- Session Chat History Persistence
- Vector Index Save / Load Controls
"""

import os
import streamlit as st
from dotenv import load_dotenv
from rag import RAGPipeline

# Load environment variables
load_dotenv()

# Set Streamlit Page Configuration
st.set_page_config(
    page_title="College Document Intelligence Assistant",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for clean, professional UI
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1E3A8A;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.0rem;
        color: #4B5563;
        margin-bottom: 1.5rem;
    }
    .source-box {
        background-color: #F3F4F6;
        border-left: 4px solid #2563EB;
        padding: 10px;
        margin-top: 5px;
        border-radius: 4px;
    }
</style>
""", unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# SESSION STATE INITIALIZATION
# -----------------------------------------------------------------------------
if "pipeline" not in st.session_state:
    st.session_state.pipeline = RAGPipeline(chunk_size=400, chunk_overlap=80, similarity_threshold=0.35)

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "processed_files" not in st.session_state:
    st.session_state.processed_files = []

# -----------------------------------------------------------------------------
# SIDEBAR CONTROL PANEL
# -----------------------------------------------------------------------------
with st.sidebar:
    st.image("https://img.icons8.com/color/96/graduation-cap.png", width=64)
    st.title("Document Manager")
    st.markdown("---")

    # API Key Warning Banner if missing
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key or api_key == "your_actual_gemini_api_key_here":
        st.warning("⚠️ `GEMINI_API_KEY` missing in `.env`. Running in local retrieval mode.")

    # PDF Upload Component
    st.subheader("1. Upload Documents")
    uploaded_files = st.file_uploader(
        "Upload College PDFs (Syllabus, Regulations, Notices):",
        type=["pdf"],
        accept_multiple_files=True
    )

    if uploaded_files:
        if st.button("⚙️ Process & Index PDFs", type="primary", use_container_width=True):
            total_chunks = 0
            with st.spinner("Extracting text, chunking, and generating embeddings..."):
                os.makedirs(os.path.join("data", "documents"), exist_ok=True)
                for uploaded_file in uploaded_files:
                    saved_path = os.path.join("data", "documents", uploaded_file.name)
                    with open(saved_path, "wb") as f:
                        f.write(uploaded_file.getbuffer())

                    indexed_count = st.session_state.pipeline.ingest_pdf(saved_path)
                    total_chunks += indexed_count
                    if uploaded_file.name not in st.session_state.processed_files:
                        st.session_state.processed_files.append(uploaded_file.name)

            st.success(f"✅ Processed {len(uploaded_files)} PDF(s) into {total_chunks} vector chunks!")

    st.markdown("---")
    st.subheader("2. Indexed Knowledge Base")
    total_vectors = st.session_state.pipeline.vector_store.index.ntotal
    st.metric("Total Indexed Chunks", total_vectors)

    if st.session_state.processed_files:
        st.markdown("**Loaded Files:**")
        for f in st.session_state.processed_files:
            st.caption(f"📄 {f}")

    # Clear Chat / Index Control
    st.markdown("---")
    if st.button("🗑️ Clear Chat History", use_container_width=True):
        st.session_state.chat_history = []
        st.rerun()

# -----------------------------------------------------------------------------
# MAIN APP CHAT INTERFACE
# -----------------------------------------------------------------------------
st.markdown('<div class="main-header">🎓 RAG College Document Intelligence Assistant</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Ask natural-language questions about college regulations, syllabi, and notices with verified page sources.</div>', unsafe_allow_html=True)

# Render Chat History
for message in st.session_state.chat_history:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if "sources" in message and message["sources"]:
            with st.expander("📚 View Cited Sources & Page Numbers"):
                for idx, src in enumerate(message["sources"], 1):
                    st.markdown(f"**Source #{idx}:** `{src['document_name']}` — **Page {src['page_number']}** *(Similarity: {src['similarity_score']:.4f})*")
                    st.caption(f"\"{src['excerpt']}\"")

# Chat Input Widget
if prompt := st.chat_input("Ask a question (e.g., 'What is the minimum attendance requirement?'):"):
    # Append User Message
    st.session_state.chat_history.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Generate Assistant Response
    with st.chat_message("assistant"):
        with st.spinner("Searching vector index and generating grounded answer..."):
            result = st.session_state.pipeline.answer_question(prompt, top_k=3)
            answer_text = result["answer"]
            sources = result["sources"]

            st.markdown(answer_text)

            if sources:
                with st.expander("📚 View Cited Sources & Page Numbers"):
                    for idx, src in enumerate(sources, 1):
                        st.markdown(f"**Source #{idx}:** `{src['document_name']}` — **Page {src['page_number']}** *(Similarity: {src['similarity_score']:.4f})*")
                        st.caption(f"\"{src['excerpt']}\"")

    # Append Assistant Message to Session State
    st.session_state.chat_history.append({
        "role": "assistant",
        "content": answer_text,
        "sources": sources
    })
