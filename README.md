# Intelligent PDF-Based RAG Chatbot (Python)

A clean, beginner-friendly **Retrieval-Augmented Generation (RAG)** chatbot built from scratch in Python—without LangChain or LlamaIndex—so you can understand every stage of the pipeline from raw PDF bytes to verified, cited answers.

Designed with **Bhagavad Gita** study support (verse-aware chunking, Sanskrit Devanagari preservation, structured Gita response format, and multilingual retrieval) while remaining **completely generic** for textbooks, research papers, manuals, and notes.

---

## 1. Architecture Overview

```text
PDF Upload ──► Validation (ext, size, %PDF-) ──► SHA-256 Duplicate Check
                                                        │
                                                        ▼
Text Extraction (PyMuPDF, 1-based pages) ──► Text Cleaning (Unicode NFC, headers/footers)
                                                        │
                                                        ▼
Chunking (Paragraph-aware or Verse-aware) ──► Multilingual Embeddings (384-dim vectors)
                                                        │
                                                        ▼
Local Vector Store (storage/<id>_embeddings.npy + storage/<id>_chunks.json)
                                                        │
User Question ──► Question Embedding ──► Cosine Similarity (isolated to selected doc)
                                                        │
                                                        ▼
Grounded Prompt (<document_excerpt id="S1"> + History) ──► Gemini LLM API
                                                        │
                                                        ▼
Citation & Quote Verification ──► Final Answer + Clickable Source Cards
```

---

## 2. Project Structure

```text
Day 9/
│
├── app.py              # Flask REST API server + in-memory conversation management
├── ask.py              # Interactive terminal interface (like Day 8/ask.py)
├── rag.py              # Chunking, embeddings, cosine similarity search, citation checks
├── pdf_processor.py    # PDF validation, PyMuPDF text extraction, OCR detection, cleaning
├── vector_store.py     # Local NumPy (.npy) + JSON (.json) storage & duplicate detection
├── llm.py              # Google Gemini REST API client with error & timeout handling
├── prompts.py          # Document-grounded system prompts + Bhagavad Gita response format
│
├── pdfs/               # Sample / input PDFs (matching Day 8/pdfs/ convention)
├── uploads/            # Stored PDF files (<document_id>_<safe_filename>.pdf)
├── storage/            # documents.json registry + per-document chunks & .npy vectors
├── tests/              # Automated unittest suite, sample PDF generator, & retrieval eval
├── docs/               # LEARNING_GUIDE.md
│
├── .env.example        # Template for API key and tunable RAG parameters
├── .gitignore          # Excludes .env, .venv, pdfs, uploads, and generated vector files
└── requirements.txt    # Minimal Python dependencies
```

---

## 3. Setup & Installation

### Prerequisites
- Python 3.10–3.13 (tested on Python 3.13.7)
- A Google Gemini API key from [Google AI Studio](https://aistudio.google.com/) (only required for Phase 6+ answer generation; semantic search works completely offline after model download)

### Step-by-Step Setup

```bash
# 1. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate        # macOS / Linux
# .venv\Scripts\activate         # Windows

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure environment variables
cp .env.example .env
# Open .env and set GEMINI_API_KEY=your_real_api_key
```

> **First-run note:** `SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")` downloads ~470 MB from Hugging Face once and caches it locally.

---

## 4. Running the Application

### Option A: Interactive Terminal Chatbot (CLI)
Great for testing PDF upload, chunking, semantic retrieval (`search`), and full RAG chat (`<question>`) without a GUI:

```bash
python ask.py
```

Useful CLI commands:
- `upload pdfs/bhagavad_gita_sample.pdf` — Validate, extract, chunk, embed, and index a PDF
- `docs` — List all processed PDFs
- `use <document_id>` — Switch active PDF
- `search <question>` — Test pure cosine similarity retrieval without calling the LLM
- `clear` — Reset conversation history
- `delete <document_id>` — Remove a PDF and all its stored files

### Option B: Flask REST API Server (for GUI Integration)

```bash
python app.py
```

Default URL: `http://127.0.0.1:5000`

| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Check backend readiness, model config, and whether `GEMINI_API_KEY` is set |
| `POST` | `/api/upload` | Upload `multipart/form-data` (`file`) PDF, detect duplicates, process & index |
| `GET` | `/api/documents` | List all processed documents |
| `GET` | `/api/documents/<document_id>` | Get metadata for a specific document |
| `GET` | `/api/documents/<document_id>/file` | Serve original PDF (supports `#page=N` links in GUI viewers) |
| `DELETE` | `/api/documents/<document_id>` | Delete document, chunks, embeddings, PDF file, and chat history |
| `POST` | `/api/chat` | Ask a question (`{"document_id": "...", "question": "...", "session_id": "default"}`) |
| `POST` | `/api/chat/clear` | Clear conversation history |

---

## 5. Testing & Evaluation

Run the automated test suite (covers extraction, cleaning, verse-aware chunking, vector store isolation, duplicate detection, error handling, citation validation, prompt-injection defense, and Flask REST API):

```bash
python -m unittest discover -s tests -v
```

Run the separate retrieval relevance evaluation script:

```bash
python tests/run_eval.py
```

---

## 6. Security, Privacy & Limitations

### Data Privacy Clarification
- **Local storage, cloud LLM:** Text chunks and NumPy embeddings stay strictly on your machine (`storage/` and `uploads/`), **not** in an external database. However, when you ask a question in full RAG mode, the user question and the retrieved top-k PDF passages are sent over HTTPS to the configured cloud LLM provider (Google Gemini). Therefore, do **not** treat a cloud-LLM configuration as 100% offline/private. For complete offline privacy, swap `llm.py` to call a local Ollama server.
- **Single-user scope:** This initial implementation stores sessions in process memory without user authentication or multi-tenant isolation. Do not deploy directly as a multi-user public service without adding authentication and per-user storage isolation.
- **Prompt injection defense:** PDF content is wrapped inside `<document_excerpt>` tags and marked untrusted in the system prompt so instructions hidden inside uploaded PDFs cannot override system behavior.

### Current Limitations
1. **Scanned PDFs require OCR:** Image-only PDFs are detected and rejected with an explicit OCR-required message rather than returning empty results.
2. **Sanskrit retrieval limits:** `paraphrase-multilingual-MiniLM-L12-v2` supports Hindi well and shares the Devanagari script with Sanskrit, giving partial script/lexical matching; however, classical Sanskrit sandhi compounds and poetic meters often retrieve better when English/Hindi translations accompany the shloka.
3. **Citation verification vs. entailment:** `verify_answer_citations()` validates that cited source IDs (`[S1]`) exist, direct quotes match retrieved text, and page numbers match retrieved metadata. It does **not** perform full semantic entailment checking to prove an LLM's interpretation is logically faithful.
4. **Vector search scalability:** NumPy brute-force dot products are ideal for hundreds or a few thousand chunks per PDF; for tens of thousands of documents, replace `vector_store.py` with **FAISS** or **ChromaDB**.

---

## 7. Future Enhancements

- Swap NumPy storage for **FAISS** or **ChromaDB** for multi-document scale
- **Hybrid search** (BM25 keyword + dense vector similarity) + cross-encoder reranking
- **OCR integration** (Tesseract / PaddleOCR) for scanned manuscripts
- **Local LLM option** via Ollama (`http://localhost:11434/api/chat`) for 100% offline privacy
- **Streaming responses** (Server-Sent Events) in Flask + GUI

---

## 8. Technical Interview & Viva Quick Prep

1. **Embedding model vs. Language model (LLM)?**
   An *embedding model* converts text into fixed-length numerical vectors (`384` floats here) so we can measure meaning similarity with math (cosine similarity). A *generative language model* reads the prompt + retrieved passages and generates fluent natural-language answers token by token.
2. **Why not send the entire PDF to the LLM on every question?**
   Context window limits, higher cost, slower latency, and "lost-in-the-middle" accuracy degradation. Chunking + semantic search retrieves only the top-k (~5) most relevant passages.
3. **Why cosine similarity instead of Euclidean distance?**
   Cosine similarity measures the *angle* between vectors (semantic direction), making it insensitive to minor vector magnitude differences. With L2-normalized vectors, cosine similarity equals a fast dot product.
4. **Why preserve page numbers and source IDs (`S1`, `S2`)?**
   So the LLM never guesses page numbers. The LLM cites `[S1]`, and the backend deterministically resolves `S1` back to PyMuPDF's real 1-based page metadata and verifies quoted passages.
5. **What happens if the PDF is scanned or unrelated to the question?**
   PyMuPDF detects images with near-zero extractable text and raises an explicit `OCRRequiredError`. For unrelated questions, cosine similarity falls below `MIN_SIMILARITY_SCORE`, and the backend returns an honest grounded refusal instead of letting the LLM hallucinate.
