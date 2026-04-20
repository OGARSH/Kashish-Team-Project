# AI Tutor System (RAG) - Project Documentation

This project is a complete AI Tutor built with Retrieval-Augmented Generation (RAG). It accepts one or more PDF files, builds a searchable knowledge base, and answers user questions using context-aware LLM responses.

## What This Project Uses

- Python: Main programming language
- Streamlit: Frontend UI
- PyPDF (`pypdf`): PDF text extraction
- SentenceTransformers: Embedding model (`all-MiniLM-L6-v2`)
- FAISS: Vector similarity database
- Gemini API or OpenAI API: Final answer generation

## Main Features

- Upload one or multiple PDFs
- Extract text from each uploaded PDF
- Chunking with overlap (default: 500 chunk size, 50 overlap)
- Embedding generation for each chunk
- FAISS vector indexing and retrieval
- Top-3 similarity search for every question
- Modes:
  - Explain: beginner-friendly explanation
  - Quiz: generates 3-5 questions with answers
  - Summary: summarizes document content
  - Exam: generates difficult exam-style questions
- Difficulty levels:
  - Beginner
  - Intermediate
  - Advanced
- Basic error handling and user-friendly messages

## File-by-File Explanation

### `app.py`
Streamlit UI layer.

Responsibilities:
- Displays uploader, mode selector, difficulty selector, and prompt input
- Triggers document processing
- Calls the RAG pipeline for answer generation
- Shows final answer, retrieved context, and similarity scores
- Handles UI-level validation (no file uploaded, no question, etc.)

### `rag_pipeline.py`
Core RAG logic.

Responsibilities:
- Extracts text from uploaded PDFs
- Splits text into chunks
- Creates embeddings using `all-MiniLM-L6-v2`
- Builds FAISS index with normalized vectors
- Retrieves top-3 relevant chunks for user query
- Builds mode-aware prompt (Explain/Quiz/Summary/Exam)
- Calls Gemini or OpenAI APIs for final generation

### `utils.py`
Helper utilities.

Responsibilities:
- Hashes uploaded files to avoid unnecessary reprocessing
- Performs overlapping text chunking
- Formats retrieved chunks into a context block for prompt input

### `requirements.txt`
Project dependencies used by this app.

### `README.md`
Project guide, setup instructions, and usage documentation.

## RAG Flow (End-to-End)

1. User uploads PDFs in the Streamlit UI.
2. Text is extracted using `pypdf.PdfReader`.
3. Text is split into overlapping chunks.
4. Each chunk is converted into embeddings.
5. Embeddings are inserted into FAISS.
6. User asks a question.
7. Query embedding is generated.
8. Top-3 similar chunks are retrieved from FAISS.
9. Retrieved context + question + mode instructions are sent to selected LLM.
10. Model returns final tutor response.

## Setup in VS Code

Run these commands in the VS Code terminal from the project folder:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

If PowerShell blocks script execution:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

## API Key Setup

Use one provider:

### Gemini
```powershell
$env:GEMINI_API_KEY="your_gemini_api_key"
```

### OpenAI
```powershell
$env:OPENAI_API_KEY="your_openai_api_key"
```

## Run the Application

```powershell
streamlit run app.py
```

Default local URL: `http://localhost:8501`

## How to Use the App

1. Upload one or more PDFs.
2. Click **Process Documents**.
3. Select mode: Explain / Quiz / Summary / Exam.
4. Select difficulty: Beginner / Intermediate / Advanced.
5. Enter your question and click **Generate Answer**.

## Error Handling Included

- Empty file upload check
- Empty question check
- Unreadable or empty PDF check
- Missing API key check
- Unsupported provider check

## Notes

- First run may take longer due to model download.
- For scanned PDFs (image-only), OCR is required before upload.
- Retrieval is fixed to top-3 chunks to match project requirement.
