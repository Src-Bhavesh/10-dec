"""Core RAG pipeline: chunking, embeddings, cosine similarity, and citation checks."""

import os
import re
import shutil
from pathlib import Path

import numpy as np
from dotenv import load_dotenv

from llm import generate_answer
from pdf_processor import extract_text_from_pdf, get_file_hash, sanitize_filename
from prompts import build_system_prompt, build_user_prompt, is_gita_context
from vector_store import (
    DEFAULT_STORAGE_DIR,
    DEFAULT_UPLOAD_DIR,
    find_by_hash,
    load_document,
    save_document,
)

load_dotenv(Path(__file__).parent / ".env")

_MODEL_CACHE = {}
DEVANAGARI_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")


def estimate_tokens(text: str) -> int:
    """Rough token count (~1.35 tokens per word) without needing a heavy tokenizer."""
    words = len((text or "").split())
    return max(1, int(words * 1.35), len(text or "") // 4)


def detect_chapter_verse(text: str) -> tuple[int | None, int | None]:
    """Find explicit (chapter, verse) numbers if clearly written; never guess."""
    norm = (text or "").translate(DEVANAGARI_DIGITS)
    patterns = [
        r"(?:chapter|ch\.?|अध्याय)\s*(\d{1,2})\s*[,.:/\-–\s]+\s*(?:verse|text|shloka|श्लोक)\s*(\d{1,3})\b",
        r"\b(?:bg|gita)\s*(\d{1,2})\s*[.:/-]\s*(\d{1,3})\b",
        r"॥\s*(\d{1,2})\s*[-.:]\s*(\d{1,3})\s*॥",
        r"\((\d{1,2})\.(\d{1,3})\)",
    ]
    for pat in patterns:
        match = re.search(pat, norm, flags=re.IGNORECASE)
        if match:
            ch, vs = int(match.group(1)), int(match.group(2))
            if 1 <= ch <= 18 and 1 <= vs <= 100:
                return ch, vs
    return None, None


def _split_into_paragraphs(text: str) -> list[str]:
    """Split text on blank lines and before explicit Chapter/Section/Verse headers."""
    blocks = []
    for para in text.split("\n\n"):
        lines = []
        for line in para.split("\n"):
            s = line.strip()
            if not s:
                continue
            starts_new = bool(
                re.match(r"^(?:chapter|ch\.?|section|अध्याय|bg|gita)\s+\d+", s, re.I)
            )
            if lines and starts_new:
                blocks.append("\n".join(lines))
                lines = [s]
            else:
                lines.append(s)
        if lines:
            blocks.append("\n".join(lines))
    return blocks


def chunk_document_pages(extracted_doc: dict, chunk_size: int = 450, overlap: int = 75) -> list[dict]:
    """Split extracted PDF pages into overlapping chunks (verse-aware for Bhagavad Gita)."""
    doc_id = extracted_doc["document_id"]
    filename = extracted_doc["filename"]

    # Collect paragraphs across all non-empty pages
    items = []
    verse_count = 0
    for page in extracted_doc["pages"]:
        if page["is_empty"]:
            continue
        for block in _split_into_paragraphs(page["cleaned_text"]):
            ch, vs = detect_chapter_verse(block)
            if ch and vs:
                verse_count += 1
            items.append({"page": page["page_number"], "text": block, "chapter": ch, "verse": vs})

    if not items:
        return []

    use_verse_mode = verse_count >= 2
    chunks = []
    buf_text, buf_pages = [], []
    buf_ch, buf_vs = None, None

    def save_chunk():
        if not buf_text:
            return
        full = "\n\n".join(buf_text)
        pages = sorted(set(buf_pages))
        page_label = f"Page {pages[0]}" if len(pages) == 1 else f"Pages {pages[0]}-{pages[-1]}"
        chunks.append({
            "chunk_id": f"{doc_id}_c{len(chunks):04d}",
            "document_id": doc_id,
            "filename": filename,
            "page_number": pages[0],
            "page_numbers": pages,
            "page_label": page_label,
            "chapter": buf_ch,
            "verse": buf_vs,
            "original_text": full,
            "cleaned_text": full,
        })

    for item in items:
        is_new_verse = (
            use_verse_mode
            and item["chapter"]
            and item["verse"]
            and (item["chapter"], item["verse"]) != (buf_ch, buf_vs)
        )
        too_big = buf_text and estimate_tokens("\n\n".join(buf_text + [item["text"]])) > chunk_size

        if (is_new_verse and buf_text) or too_big:
            save_chunk()
            # Keep word overlap for general PDFs; keep verses cleanly separated in Gita mode
            if not use_verse_mode and overlap > 0:
                tail_words = " ".join(buf_text)[-overlap * 5 :].split()
                buf_text = [" ".join(tail_words[-int(overlap * 0.75) :])] if tail_words else []
            else:
                buf_text = []
            buf_pages, buf_ch, buf_vs = [], None, None

        buf_text.append(item["text"])
        buf_pages.append(item["page"])
        if buf_ch is None and item["chapter"]:
            buf_ch, buf_vs = item["chapter"], item["verse"]

    save_chunk()
    # Drop tiny standalone book-title header chunk if verse chunks exist
    if use_verse_mode and len(chunks) > 1 and chunks[0]["chapter"] is None and estimate_tokens(chunks[0]["cleaned_text"]) < 15:
        chunks.pop(0)
    return chunks


# ---------------------------------------------------------------------------
# Embeddings & Cosine Similarity Search
# ---------------------------------------------------------------------------

def get_embedding_model_name() -> str:
    return os.getenv("EMBEDDING_MODEL", "paraphrase-multilingual-MiniLM-L12-v2").strip()


def load_embedding_model(model_name: str | None = None):
    """Load and cache the SentenceTransformer model."""
    from sentence_transformers import SentenceTransformer

    name = model_name or get_embedding_model_name()
    if name not in _MODEL_CACHE:
        _MODEL_CACHE[name] = SentenceTransformer(name)
    return _MODEL_CACHE[name]


def generate_embeddings(chunks: list[dict], model_name: str | None = None) -> np.ndarray:
    """Convert text chunks into a 2D NumPy matrix of normalized vectors."""
    if not chunks:
        return np.empty((0, 0), dtype=np.float32)
    model = load_embedding_model(model_name)
    texts = [c["cleaned_text"] for c in chunks]
    vectors = model.encode(texts, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False)
    return np.asarray(vectors, dtype=np.float32)


def embed_question(question: str, model_name: str | None = None) -> np.ndarray:
    """Convert a question into a 1D vector using the exact same embedding model."""
    if not (question or "").strip():
        raise ValueError("Question cannot be empty.")
    model = load_embedding_model(model_name)
    vector = model.encode(question.strip(), convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False)
    return np.asarray(vector, dtype=np.float32)


def cosine_similarity(query_vec: np.ndarray, doc_matrix: np.ndarray) -> np.ndarray:
    """Compute cosine similarity: (A · B) / (||A|| * ||B||)."""
    q_norm = np.linalg.norm(query_vec)
    d_norms = np.linalg.norm(doc_matrix, axis=1)
    denom = np.maximum(d_norms * q_norm, 1e-12)
    return (np.dot(doc_matrix, query_vec) / denom).astype(np.float32)


def retrieve_relevant_chunks(
    question: str,
    document_id: str,
    top_k: int | None = None,
    min_score: float | None = None,
    storage_dir: Path = DEFAULT_STORAGE_DIR,
) -> dict:
    """Find the top-k most similar chunks inside the selected PDF."""
    if not (question or "").strip():
        raise ValueError("Please enter a non-empty question.")
    if not (document_id or "").strip():
        raise ValueError("Please select a PDF document first.")

    doc_meta, chunks, embeddings = load_document(document_id, storage_dir)
    k = top_k or int(os.getenv("TOP_K_RESULTS", "5"))
    threshold = min_score if min_score is not None else float(os.getenv("MIN_SIMILARITY_SCORE", "0.25"))

    q_vec = embed_question(question, model_name=doc_meta.get("embedding_model"))
    scores = cosine_similarity(q_vec, embeddings)
    ranked = np.argsort(scores)[::-1]
    top_raw = float(scores[ranked[0]]) if len(ranked) > 0 else 0.0

    results = []
    for idx in ranked[:k]:
        score = float(scores[idx])
        if score >= threshold:
            results.append({
                "source_id": f"S{len(results) + 1}",
                "similarity_score": round(score, 4),
                "chunk": chunks[int(idx)],
            })

    return {
        "document_id": document_id,
        "filename": doc_meta["filename"],
        "top_raw_score": round(top_raw, 4),
        "threshold_used": threshold,
        "results": results,
    }


# ---------------------------------------------------------------------------
# Citation Verification & End-to-End Functions
# ---------------------------------------------------------------------------

def verify_citations(answer_text: str, retrieved_chunks: list[dict]) -> tuple[str, list[dict], dict]:
    """Verify [S#] IDs, quotes, and page numbers against retrieved chunks."""
    valid_ids = {item["source_id"] for item in retrieved_chunks}
    cited = list(dict.fromkeys(re.findall(r"\[(S\d+)\]", answer_text)))
    valid_cited = [s for s in cited if s in valid_ids]
    invalid_cited = [s for s in cited if s not in valid_ids]

    cleaned = answer_text
    for bad in invalid_cited:
        cleaned = re.sub(rf"\[{bad}\]", f"[unverified citation removed: {bad}]", cleaned)

    corpus = " ".join(re.sub(r"\s+", " ", item["chunk"]["original_text"]) for item in retrieved_chunks)
    unverified_quotes = []
    for quote in re.findall(r'["“]([^"”]{12,300})["”]', cleaned):
        if re.sub(r"\s+", " ", quote).strip() not in corpus:
            unverified_quotes.append(quote)

    valid_pages = {p for item in retrieved_chunks for p in item["chunk"]["page_numbers"]}
    bad_pages = [
        f"Page {p}" for p in re.findall(r"\bPage\s+(\d+)\b", cleaned, re.I) if int(p) not in valid_pages
    ]

    sources = [
        {
            "source_id": item["source_id"],
            "chunk_id": item["chunk"]["chunk_id"],
            "document_id": item["chunk"]["document_id"],
            "filename": item["chunk"]["filename"],
            "page_number": item["chunk"]["page_number"],
            "page_numbers": item["chunk"]["page_numbers"],
            "page_label": item["chunk"]["page_label"],
            "chapter": item["chunk"]["chapter"],
            "verse": item["chunk"]["verse"],
            "similarity_score": item["similarity_score"],
            "excerpt": item["chunk"]["original_text"],
            "cited_in_answer": item["source_id"] in valid_cited,
        }
        for item in retrieved_chunks
    ]

    if invalid_cited or unverified_quotes or bad_pages:
        status = "unverified"
    elif valid_cited:
        status = "verified"
    else:
        status = "partially_verified"

    report = {
        "status": status,
        "cited_source_ids": valid_cited,
        "invalid_source_ids": invalid_cited,
        "unverified_quotes": unverified_quotes,
        "mismatched_references": bad_pages,
    }
    return cleaned, sources, report


def process_pdf(
    file_path: str | Path,
    original_filename: str | None = None,
    upload_dir: Path = DEFAULT_UPLOAD_DIR,
    storage_dir: Path = DEFAULT_STORAGE_DIR,
) -> dict:
    """Validate, deduplicate, extract, chunk, embed, and store a PDF."""
    file_hash = get_file_hash(file_path) if Path(file_path).is_file() else ""
    existing = find_by_hash(file_hash, storage_dir) if file_hash else None
    if existing:
        return {"status": "duplicate", "already_exists": True, "message": "PDF already processed.", "document": existing}

    extracted = extract_text_from_pdf(file_path)
    doc_id = extracted["document_id"]
    safe_name = sanitize_filename(original_filename or extracted["filename"])

    Path(upload_dir).mkdir(parents=True, exist_ok=True)
    saved_pdf = Path(upload_dir) / f"{doc_id}_{safe_name}"
    shutil.copy2(file_path, saved_pdf)

    chunks = chunk_document_pages(
        extracted,
        chunk_size=int(os.getenv("CHUNK_SIZE_TOKENS", "450")),
        overlap=int(os.getenv("CHUNK_OVERLAP_TOKENS", "75")),
    )
    model_name = get_embedding_model_name()
    embeddings = generate_embeddings(chunks, model_name=model_name)

    meta = save_document(
        {
            "document_id": doc_id,
            "filename": safe_name,
            "file_hash": extracted["file_hash"],
            "total_pages": extracted["total_pages"],
            "embedding_model": model_name,
            "stored_path": str(saved_pdf),
        },
        chunks,
        embeddings,
        storage_dir=storage_dir,
    )
    return {
        "status": "processed",
        "already_exists": False,
        "message": f"Processed '{safe_name}' ({len(chunks)} chunks, {extracted['total_pages']} pages).",
        "document": meta,
    }


def ask_rag(
    question: str,
    document_id: str,
    history: list[dict] | None = None,
    storage_dir: Path = DEFAULT_STORAGE_DIR,
) -> dict:
    """Full RAG query: retrieve chunks -> build prompt -> call Gemini -> verify citations."""
    retrieval = retrieve_relevant_chunks(question, document_id, storage_dir=storage_dir)
    chunks = retrieval["results"]

    if not chunks:
        return {
            "success": True,
            "grounded": False,
            "document_id": document_id,
            "filename": retrieval["filename"],
            "answer": f"No relevant passages found in {retrieval['filename']} for that question.",
            "sources": [],
            "verification": {"status": "no_relevant_context"},
            "is_bhagavad_gita": False,
        }

    use_gita = is_gita_context(retrieval["filename"], chunks)
    system_prompt = build_system_prompt(use_gita)
    user_prompt = build_user_prompt(question, chunks, history=history)
    llm_res = generate_answer(system_prompt, user_prompt)
    cleaned_answer, sources, verification = verify_citations(llm_res["text"], chunks)

    return {
        "success": True,
        "grounded": True,
        "document_id": document_id,
        "filename": retrieval["filename"],
        "answer": cleaned_answer,
        "sources": sources,
        "verification": verification,
        "is_bhagavad_gita": use_gita,
        "model": llm_res["model"],
    }


if __name__ == "__main__":
    sample = Path(__file__).parent / "pdfs" / "bhagavad_gita_sample.pdf"
    if sample.exists():
        doc = process_pdf(sample)["document"]
        q = input("Question: ").strip()
        if q:
            hits = retrieve_relevant_chunks(q, doc["document_id"], top_k=3)
            for h in hits["results"]:
                print(f"\n[{h['source_id']}] score={h['similarity_score']} | {h['chunk']['page_label']}")
                print(h["chunk"]["original_text"])
