"""Core Retrieval-Augmented Generation (RAG) logic for the AI Tutor."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import faiss
import numpy as np
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

from utils import chunk_text, format_context


@dataclass
class RetrievalResult:
    """Represents retrieval output from the vector database."""

    chunks: List[str]
    scores: List[float]


class RAGTutor:
    """End-to-end RAG pipeline for PDF-based tutoring."""

    def __init__(self, embedding_model_name: str = "all-MiniLM-L6-v2") -> None:
        self.embedder = SentenceTransformer(embedding_model_name)
        self.index: Optional[faiss.IndexFlatIP] = None
        self.chunks: List[str] = []
        self.metadata: List[Dict[str, str]] = []

    def extract_text_from_pdfs(self, uploaded_files: List) -> str:
        """Extract and concatenate text from one or multiple PDFs."""
        all_text_parts: List[str] = []
        for file in uploaded_files:
            try:
                # Step 1: Read each PDF and extract page-wise text.
                file.seek(0)
                reader = PdfReader(file)
                pages = [page.extract_text() or "" for page in reader.pages]
                doc_text = "\n".join(pages).strip()
                if doc_text:
                    all_text_parts.append(doc_text)
            except Exception as exc:
                raise ValueError(f"Unable to read PDF '{file.name}': {exc}") from exc

        combined = "\n\n".join(all_text_parts).strip()
        if not combined:
            raise ValueError("No readable text found in the uploaded PDF files.")
        return combined

    def build_vector_store(
        self,
        full_text: str,
        chunk_size: int = 500,
        chunk_overlap: int = 50,
    ) -> int:
        """Chunk text, embed chunks, and build a FAISS cosine-similarity index."""
        # Step 2: Split combined text into overlapping chunks.
        self.chunks = chunk_text(full_text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        if not self.chunks:
            raise ValueError("Chunking produced zero chunks. Check your input PDFs.")

        self.metadata = [{"chunk_id": str(i)} for i in range(len(self.chunks))]

        # Step 3: Convert each chunk into a dense embedding vector.
        embeddings = self.embedder.encode(self.chunks, convert_to_numpy=True, show_progress_bar=False)
        embeddings = embeddings.astype("float32")

        # L2-normalization lets inner product behave like cosine similarity.
        faiss.normalize_L2(embeddings)

        dim = embeddings.shape[1]
        # Step 4: Store embeddings in a FAISS index for retrieval.
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(embeddings)
        return len(self.chunks)

    def retrieve(self, query: str, top_k: int = 3) -> RetrievalResult:
        """Retrieve top-k relevant chunks for a user query."""
        if self.index is None or not self.chunks:
            raise ValueError("Vector store is not built yet. Upload and process PDFs first.")
        if not query.strip():
            raise ValueError("Query cannot be empty.")

        # Step 5: Embed the user query and search top-k similar chunks.
        query_embedding = self.embedder.encode([query], convert_to_numpy=True).astype("float32")
        faiss.normalize_L2(query_embedding)

        scores, indices = self.index.search(query_embedding, top_k)
        result_chunks: List[str] = []
        result_scores: List[float] = []

        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            result_chunks.append(self.chunks[idx])
            result_scores.append(float(score))

        return RetrievalResult(chunks=result_chunks, scores=result_scores)

    def _build_instruction(self, mode: str, difficulty: str) -> str:
        """Build task-specific instruction text for the LLM."""
        base = (
            "You are an AI tutor. Answer strictly from the provided context. "
            "If the context does not contain the answer, say: 'I could not find this in the provided documents.'"
        )

        difficulty_rules = {
            "Beginner": "Use simple words, short sentences, and clear examples.",
            "Intermediate": "Use moderate detail with practical examples.",
            "Advanced": "Use technical depth, concise explanations, and precise terminology.",
        }

        mode_rules = {
            "Explain": "Explain the concept clearly and step-by-step.",
            "Summary": "Summarize the key points as a compact study note.",
            "Quiz": "Generate 3 to 5 quiz questions from the context. Use a mix of conceptual and factual checks, then provide answer keys.",
            "Exam": "Generate difficult exam-style questions from the context and include concise model answers.",
        }

        return f"{base}\n{difficulty_rules.get(difficulty, '')}\n{mode_rules.get(mode, '')}"

    def _build_prompt(self, context: str, question: str, mode: str, difficulty: str) -> str:
        """Create a structured prompt containing context, question, and strict instructions."""
        instruction = self._build_instruction(mode=mode, difficulty=difficulty)
        return (
            "### Context\n"
            f"{context}\n\n"
            "### Question\n"
            f"{question}\n\n"
            "### Instruction\n"
            f"{instruction}\n"
        )

    def _call_gemini(self, prompt: str) -> str:
        """Call Gemini API for generation."""
        api_key = os.getenv("GEMINI_API_KEY", "AIzaSyBZbKfCV_HA0LfSJJ7ZGEUo2HZmrcTXeIg").strip()
        if not api_key:
            raise ValueError("GEMINI_API_KEY is not set.")

        try:
            import google.generativeai as genai
        except ImportError as exc:
            raise ImportError("google-generativeai package is not installed.") from exc

        genai.configure(api_key=api_key)
        model = genai.GenerativeModel("gemini-2.5-flash")
        response = model.generate_content(prompt)
        text = (response.text or "").strip()
        return text or "No response generated by Gemini."

    def _call_openai(self, prompt: str) -> str:
        """Call OpenAI API for generation (fallback option)."""
        api_key = os.getenv("OPENAI_API_KEY","").strip()
        if not api_key:
            raise ValueError("OPENAI_API_KEY is not set.")

        try:
            from openai import OpenAI
        except ImportError as exc:
            raise ImportError("openai package is not installed.") from exc

        client = OpenAI(api_key=api_key)
        completion = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": "You are a precise tutor."},
                {"role": "user", "content": prompt},
            ],
            temperature=0.2,
        )
        return completion.choices[0].message.content.strip()

    def answer_question(
        self,
        question: str,
        mode: str = "Explain",
        difficulty: str = "Beginner",
        top_k: int = 3,
        provider: str = "gemini",
    ) -> Tuple[str, RetrievalResult, str]:
        """Retrieve context and generate an answer using the selected LLM provider."""
        # Step 6: Retrieve context and build a mode-aware prompt for the LLM.
        retrieval = self.retrieve(question, top_k=top_k)
        context = format_context(retrieval.chunks)
        prompt = self._build_prompt(context=context, question=question, mode=mode, difficulty=difficulty)

        provider = provider.lower().strip()
        if provider == "gemini":
            answer = self._call_gemini(prompt)
        elif provider == "openai":
            answer = self._call_openai(prompt)
        else:
            raise ValueError("Unsupported provider. Use 'gemini' or 'openai'.")

        return answer, retrieval, context
