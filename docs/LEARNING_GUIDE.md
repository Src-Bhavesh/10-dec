# Beginner-Friendly RAG Learning & Architecture Guide

This guide explains **how every concept, pipeline stage, and Python file works** in this project—first in plain everyday language, then technically, and finally with a concrete example from our codebase.

---

## 1. Core Concepts Explained Simply

### What is an Embedding vs. a Language Model (LLM)?
- **Simple language:** Think of an **embedding model** like a librarian who reads a paragraph and writes down GPS coordinates representing its *meaning*—so two paragraphs about "controlling anger" land near each other on the map, even if one uses Hindi and one uses English. Think of an **LLM (generative language model)** like an articulate teacher who reads the retrieved pages and writes a clear explanation for you.
- **Technical explanation:**
  - `SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")` maps text of arbitrary length into a fixed-size dense vector of **384 floating-point numbers** (`shape=(N, 384)`, dtype `float32`). It does **not** generate text.
  - `gemini-2.5-flash` is an autoregressive generative transformer that reads tokens (`systemInstruction` + retrieved `<document_excerpt>`s + question) and predicts output tokens step by step.
- **Project example:** `rag.py` uses `generate_embeddings()` (384-dim vectors) for fast similarity search, and `llm.py` uses `call_gemini_chat()` to write the final grounded answer.

### Why Chunking? (Why Not Send the Whole PDF to the LLM?)
- **Simple language:** Handing a 400-page book to a teacher for a 1-sentence question wastes time, costs more, and causes them to miss details buried in the middle. Giving them only the 3–5 relevant pages gives a sharper, faster answer.
- **Technical explanation:** LLMs have finite context windows, cost scales per input token, latency rises with prompt length, and long prompts suffer from "lost-in-the-middle" attention dilution.
- **Chunk size & overlap:** Default `CHUNK_SIZE_TOKENS=450` keeps chunks focused; `CHUNK_OVERLAP_TOKENS=75` repeats ~55 words across consecutive general chunks so a sentence split across a boundary still retains context.
- **Bhagavad Gita verse-aware mode:** When verse markers (`Chapter 2, Verse 47`, `BG 2.47`, `॥ २-४७ ॥`) are detected, `chunk_document_pages()` keeps the Sanskrit shloka, translation, and commentary together as one semantic unit.

### Multilingual Embeddings & Sanskrit Retrieval Limitations
- `paraphrase-multilingual-MiniLM-L12-v2` was trained on 50+ languages including **English** and **Hindi** (which shares the Devanagari script with Sanskrit).
- **Strength:** English questions match English/Hindi commentary, and Hindi questions (`"क्रोध को कैसे नियंत्रित करें?"`) match English/Hindi/Devanagari passages well (`score=0.53`–`0.69` in our evaluation!).
- **Limitation with pure Sanskrit:** Classical Sanskrit uses heavy compound words (*samāsa*), phonetic joining (*sandhi*, e.g. `सङ्गोऽस्त्वकर्मणि`), and poetic syntax that MiniLM was not heavily pretrained on. Therefore, pure Sanskrit shlokas retrieve far more reliably when accompanied by an English or Hindi translation in the PDF.

### Cosine Similarity Intuition
- **Simple language:** Imagine two arrows starting at `(0, 0)`. If both point in almost the same direction (e.g. "calm your anger" and "control rage"), the angle between them is close to `0°`, so `cos(0°) = 1.0`. If they point in unrelated directions (`90°`), `cos(90°) = 0.0`.
- **Math:**
  $$\text{cosine\_similarity}(A, B) = \frac{A \cdot B}{\|A\| \|B\|}$$
- **Tiny 3D example:**
  - Vector `A = [1, 1, 0]` (about anger) and `B = [2, 2, 0]` (longer text about anger):
    `dot(A, B) = 4`, `||A|| = sqrt(2)`, `||B|| = sqrt(8) = 2*sqrt(2)`, so `4 / (sqrt(2) * 2*sqrt(2)) = 1.0`!
  - Notice that cosine similarity ignores text length and focuses purely on *semantic direction*.
- **Important warning:** A cosine score like `0.57` is a *relative ranking similarity metric*, **not** a percentage probability that the answer is 57% true!

### Local Vector Store (`NumPy + JSON`) vs. FAISS / ChromaDB
- **What a vector database does:** Stores embeddings paired with text/metadata and answers nearest-neighbor queries quickly.
- **Why NumPy + JSON works now:** For a single PDF (hundreds or a few thousand chunks), multiplying a `(500, 384)` float32 matrix by a `(384,)` query vector takes under 1 millisecond in NumPy, with zero server setup.
- **When to upgrade:** Once you index tens of thousands of documents or millions of chunks, brute-force scanning slows down—that is when **FAISS** (approximate nearest neighbor index in RAM/disk) or **ChromaDB** (persistent embedded vector DB with metadata filtering) becomes valuable.

### Prompting, Temperature, Hallucinations, and Citation Verification
- **Tokens & Temperature:** Tokens are word pieces (`~0.75` words). `LLM_TEMPERATURE=0.2` keeps word selection focused and deterministic rather than creative.
- **How hallucinations happen & why RAG reduces them:** LLMs predict plausible text from training memory even when they do not know your PDF's exact wording. RAG grounds the prompt in real retrieved excerpts (`[S1]`, `[S2]`), reducing hallucinations—but an LLM can still misread or over-extrapolate a passage, which is why RAG *reduces* rather than *eliminates* errors.
- **Citation Existence vs. Claim Verification:**
  - `verify_answer_citations()` checks **existence & literal fidelity**: Does `[S1]` exist? Does a quoted phrase appear verbatim in retrieved text? Does `Page 2` match the retrieved chunk's page?
  - Full **semantic entailment** (proving whether `[S1]` logically supports a subtle interpretation) requires human reading or a separate NLI/verification model.

### HTTP API Basics (`app.py`)
- **HTTP Methods:** `GET` reads data (`/api/documents`), `POST` creates/submits work (`/api/upload`, `/api/chat`), `DELETE` removes resources (`/api/documents/<id>`).
- **Status Codes used:** `200 OK`, `201 Created`, `400 Bad Request` (missing/bad input), `404 Not Found`, `413 Payload Too Large`, `422 Unprocessable Entity` (scanned/empty PDF), `429 Rate Limit`, `503 Service Unavailable` (missing key/network down), `504 Gateway Timeout`.

---

## 2. Stage-by-Stage RAG Pipeline Data Flow

| Stage | What It Does | Input | Output | Library | If It Fails |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 1. Upload & Validate | Checks `.pdf`, size limit, `%PDF-` header | Uploaded file path | Validated `Path` | `pathlib`, `os` | Raises `PDFValidationError` (HTTP 400/413) |
| 2. Duplicate Check | Computes SHA-256 hash | PDF bytes | Existing doc meta or `None` | `hashlib` | Returns existing doc cleanly (HTTP 200) |
| 3. Text Extraction | Reads pages + 1-based page numbers + image counts | Validated PDF | `pages` dict list | `pymupdf` | Raises `OCRRequiredError` / `PDFExtractionError` (422) |
| 4. Text Cleaning | Unicode NFC, strips boilerplate headers, keeps shlokas | Raw page text | `raw_text` + `cleaned_text` | `unicodedata`, `re` | Preserves raw fallback |
| 5. Chunking | Paragraph or Gita verse-aware splitting with overlap | Cleaned pages | List of chunk dicts + metadata | Python (`re`) | Raises `ValueError` if 0 chunks |
| 6. Embedding | Encodes `cleaned_text` into 384-dim unit vectors | Chunk list | `np.ndarray` `(N, 384)` | `sentence_transformers` | Model download/network error reported |
| 7. Vector Storage | Writes `.npy` vectors + `_chunks.json` + `documents.json` | Chunks + vectors | Saved doc metadata | `numpy`, `json` | Validates `len(chunks) == shape[0]` |
| 8. Question & Search | Embeds question, computes cosine similarity in doc | Question + `doc_id` | Ranked `S1..Sk` chunks | `numpy`, `sentence_transformers` | Empty/missing doc -> 400/404; low score -> honest refusal |
| 9. Prompt Build | Wraps excerpts in `<document_excerpt>` + history | Retrieved chunks + question | `system_prompt`, `user_prompt` | `prompts.py` | Falls back to generic format |
| 10. LLM & Verify | Calls Gemini API, validates `[S#]`, quotes, pages | Prompts | Verified answer + `sources` | `requests`, `rag.py` | Raises `LLMError` (401/429/503/504) |

---

## 3. Module-by-Module Code Reference

### `pdf_processor.py`
1. **Problem solved:** Safely turns an untrusted user PDF file into clean, page-numbered text while rejecting bad or scanned PDFs.
2. **Why needed:** Prevents path traversal attacks, detects image-only PDFs needing OCR, and keeps Devanagari/Sanskrit characters intact.
3. **Libraries:** `pymupdf` (PDF parsing), `hashlib` (SHA-256), `unicodedata` (NFC), `re`, `uuid`, `pathlib`.
4. **Key functions & variables:**
   - `sanitize_filename(filename)` -> strips `../` traversal and unsafe symbols.
   - `validate_pdf_file(file_path, max_size_mb)` -> enforces `.pdf`, size, and `%PDF-` header.
   - `clean_page_text(text)` / `remove_repeated_headers_and_footers(page_texts)` -> normalizes whitespace and strips repeating headers while keeping shlokas and headings.
   - `extract_text_from_pdf(file_path)` -> returns `document_id`, `filename`, `file_hash`, `total_pages`, `empty_pages`, and `pages`.
5. **Example execution:**
   ```bash
   python -c "from pdf_processor import extract_text_from_pdf; print(extract_text_from_pdf('book.pdf')['total_pages'])"
   ```
6. **Common errors & fixes:**
   - `OCRRequiredError`: The PDF contains scanned page images without text. Use a text-based PDF or add OCR later.
   - `PDFValidationError: missing %PDF- header`: A `.txt` or `.docx` file was renamed to `.pdf`. Export a genuine PDF.

### `vector_store.py`
1. **Problem solved:** Persists chunks and numerical vectors locally without setting up an external database server.
2. **Why needed:** Saves embeddings so you do not re-encode the PDF on every restart, prevents duplicate indexing, and enforces document isolation.
3. **Libraries:** `numpy` (`.npy` binary arrays), `json` (UTF-8 chunk & registry storage), `pathlib`, `datetime`.
4. **Key functions:** `find_document_by_hash`, `save_document_data`, `load_document_data`, `list_documents`, `get_document`, `delete_document`.
5. **Important invariant:** `len(chunks) == embeddings.shape[0]` is checked on both save and load.
6. **Common errors & fixes:**
   - `FileNotFoundError`: Invalid `document_id` or `storage/` files were manually deleted. Re-upload the PDF.

### `rag.py`
1. **Problem solved:** Coordinates chunking, embedding, cosine search, prompt invocation, and citation verification.
2. **Why needed:** Implements the core RAG algorithms transparently without framework magic.
3. **Libraries:** `numpy`, `sentence_transformers` (lazy-loaded in `load_embedding_model`), `dotenv`, `shutil`, `re`.
4. **Key functions:**
   - `chunk_document_pages(...)` -> general paragraph chunking + Gita verse-aware grouping.
   - `generate_embeddings(chunks)` / `embed_question(question)` -> returns L2-normalized `float32` vectors.
   - `cosine_similarity_scores(query_vector, doc_embeddings)` -> computes exact cosine similarity.
   - `retrieve_relevant_chunks(question, document_id, top_k=5)` -> returns ranked `S1..Sk` chunks above `MIN_SIMILARITY_SCORE`.
   - `verify_answer_citations(answer_text, retrieved_chunks)` -> strips invalid `[S#]` tags and checks verbatim quotes & pages.
   - `process_and_index_pdf(...)` & `answer_question(...)` -> end-to-end ingestion and querying.
5. **Common errors & fixes:**
   - `ValueError: Embedding dimension mismatch`: You changed `EMBEDDING_MODEL` in `.env` after indexing a PDF. Re-upload or delete and re-index that PDF.

### `prompts.py` & `llm.py`
1. **Problem solved:** Separates behavioral rules/formatting (`prompts.py`) from HTTP API communication (`llm.py`).
2. **Why needed:** Keeps instructions modular, defends against PDF prompt injection (`<document_excerpt>`), and handles Gemini API failures cleanly.
3. **Important security detail:** `llm.py` passes `GEMINI_API_KEY` via the `x-goog-api-key` HTTP header instead of `?key=` in the URL so URLs in logs never expose your key.
4. **Common errors & fixes:**
   - `LLMError (missing_api_key, 503)`: Copy `.env.example` to `.env` and add `GEMINI_API_KEY`.
   - `LLMError (rate_limit, 429)`: Free-tier requests per minute exceeded; wait briefly and retry.
   - `LLMError (model_unavailable, 400)`: Check `LLM_MODEL` spelling in `.env`.

### `app.py` & `ask.py`
1. **Problem solved:** Provides both an HTTP REST backend (`app.py`) for any GUI and a standalone terminal chatbot (`cli.py`) for immediate testing.
2. **Why needed:** Lets you verify the entire backend before connecting your frontend, and keeps conversation history bounded (`MAX_HISTORY_TURNS`).
3. **Common errors & fixes:**
   - `413 Payload Too Large`: File exceeds `MAX_UPLOAD_MB` in `.env`.
   - Browser CORS blocked when GUI connects: Add your frontend origin (e.g. `http://localhost:5173`) to `CORS_ALLOWED_ORIGINS` in `.env`.
