"""Streamlit app for an AI Tutor System using RAG."""

from __future__ import annotations

import streamlit as st

from rag_pipeline import RAGTutor
from utils import hash_uploaded_files


st.set_page_config(page_title="AI Tutor RAG", page_icon="📘", layout="wide")

st.markdown(
    """
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

        /* Minimalistic, clean modern UI overrides */
        .stApp {
            font-family: 'Inter', sans-serif;
        }

        /* Hero Banner */
        .hero {
            padding: 32px 32px;
            border-radius: 12px;
            background: linear-gradient(135deg, #0f766e 0%, #14b8a6 100%);
            color: white;
            margin-bottom: 24px;
            box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1), 0 2px 4px -1px rgba(0, 0, 0, 0.06);
            display: flex;
            flex-direction: column;
            align-items: center;
            text-align: center;
        }

        .hero h1 {
            font-size: 2.25rem;
            font-weight: 700;
            margin: 0;
            padding-bottom: 12px;
        }

        .hero p {
            margin: 0;
            font-size: 1.1rem;
            font-weight: 400;
            opacity: 0.9;
        }

        /* Adjust sidebar width slightly */
        [data-testid="stSidebar"] {
            min-width: 320px;
            background-color: #F1F5F9;
        }
        
        /* Smooth transitions on buttons */
        .stButton>button {
            transition: all 0.2s ease-in-out;
            border-radius: 8px;
            font-weight: 500;
        }
        .stButton>button:hover {
            transform: translateY(-2px);
        }
        
        /* Expander headers bolder */
        .streamlit-expanderHeader {
            font-weight: 600;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class='hero'>
        <h1>AI Tutor System (RAG)</h1>
        <p>Upload PDFs, ask questions, and learn with Explain, Quiz, Summary, and Exam modes.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

@st.cache_resource(show_spinner="Loading embedding model (this may take a minute on first run)...")
def get_rag_tutor():
    return RAGTutor()

if "rag" not in st.session_state:
    st.session_state.rag = get_rag_tutor()
if "doc_hash" not in st.session_state:
    st.session_state.doc_hash = ""
if "is_ready" not in st.session_state:
    st.session_state.is_ready = False

with st.sidebar:
    st.header("Configuration")
    provider = st.selectbox("LLM Provider", ["gemini", "openai"], index=0)
    st.caption("Retrieval is fixed to top 3 chunks as per project requirements.")
    chunk_size = st.slider("Chunk Size", min_value=300, max_value=1000, value=500, step=50)
    chunk_overlap = st.slider("Chunk Overlap", min_value=20, max_value=200, value=50, step=10)

col_upload, col_chat = st.columns([1, 2], gap="large")

with col_upload:
    with st.container(border=True):
        st.subheader("1) Document Upload 📤")
        # Step 1: Accept one or multiple PDF uploads.
        uploaded_files = st.file_uploader(
            "Upload one or multiple PDF files",
            type=["pdf"],
            accept_multiple_files=True,
            help="Supported format: PDF up to 200MB."
        )

        process_clicked = st.button("Process Documents ✨", use_container_width=True)

        if process_clicked:
            if not uploaded_files:
                st.error("Please upload at least one PDF file first.", icon="❌")
            else:
                # Step 2: Reprocess only when file content changes.
                current_hash = hash_uploaded_files(uploaded_files)
                if current_hash == st.session_state.doc_hash and st.session_state.is_ready:
                    st.info("These PDFs are already processed! Scroll to the right and start asking questions.", icon="ℹ️")
                else:
                    with st.status("Building your learning assistant...", expanded=True) as status:
                        try:
                            st.write("Extracting text from PDF...")
                            text = st.session_state.rag.extract_text_from_pdfs(uploaded_files)
                            
                            st.write("Chunking text and building vector database...")
                            total_chunks = st.session_state.rag.build_vector_store(
                                full_text=text,
                                chunk_size=chunk_size,
                                chunk_overlap=chunk_overlap,
                            )
                            
                            st.session_state.doc_hash = current_hash
                            st.session_state.is_ready = True
                            
                            status.update(label=f"Ready! Indexed {total_chunks} chunks.", state="complete", expanded=False)
                            st.success(f"Successfully processed {len(uploaded_files)} PDF(s).", icon="✅")
                        except Exception as exc:
                            st.session_state.is_ready = False
                            status.update(label="Processing Failed", state="error", expanded=False)
                            st.error(f"Document processing failed: {exc}")

with col_chat:
    with st.container(border=True):
        st.subheader("2) Tutor Chat 💬")

        col1, col2 = st.columns(2)
        with col1:
            mode = st.selectbox("Mode", ["Explain", "Quiz", "Summary", "Exam"], index=0, help="What do you want the tutor to do?")
        with col2:
            difficulty = st.selectbox("Difficulty", options=["Beginner", "Intermediate", "Advanced"], index=0, help="Select the complexity level.")

        placeholder = {
            "Explain": "Ask a question from your uploaded PDFs...",
            "Quiz": "Ask for a quiz (e.g., 'Create a quiz on neural networks').",
            "Summary": "Ask for a summary (e.g., 'Summarize chapter 2 key points').",
            "Exam": "Ask for difficult exam-style questions from the uploaded content.",
        }

        question = st.text_area("Your Request", placeholder=placeholder[mode], height=150)
        ask_clicked = st.button("Generate Answer 🚀", type="primary", use_container_width=True)

        if ask_clicked:
            if not st.session_state.is_ready:
                st.warning("Please process your PDF documents first (Step 1).", icon="⚠️")
            elif not question.strip() and mode != "Summary":
                st.warning("Please specify exactly what you want to ask or learn.", icon="⚠️")
            else:
                if mode == "Summary" and not question.strip():
                    question = "Summarize the most important points from the uploaded documents."

                with st.spinner("Fetching relevant contexts and formulating an answer..."):
                    try:
                        # Step 5: Retrieve top-3 relevant chunks and generate final answer.
                        answer, retrieval, context = st.session_state.rag.answer_question(
                            question=question,
                            mode=mode,
                            difficulty=difficulty,
                            top_k=3,
                            provider=provider,
                        )

                        st.markdown("---")
                        st.markdown("### Answer")
                        
                        st.info(answer)

                        with st.expander("🔍 View Retrieved Context & Debug Info"):
                            st.text_area("Raw Context Fed to LLM:", context, height=200, disabled=True)
                            
                            st.markdown("#### Embedding Similarity Sources")
                            for idx, score in enumerate(retrieval.scores, start=1):
                                st.progress(score, text=f"Chunk {idx} Match Alignment ({score:.2f})")

                    except Exception as exc:
                        st.error(f"Failed to generate answer: {exc}", icon="❌")

st.caption("made by Arsh , Aarushi , Khushi , Kashish.")
