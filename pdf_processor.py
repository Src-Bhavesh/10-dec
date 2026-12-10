"""Validate, extract, and clean text page-by-page from a PDF using PyMuPDF."""

import hashlib
import os
import re
import unicodedata
import uuid
from pathlib import Path

import pymupdf


def sanitize_filename(filename: str) -> str:
    """Keep filenames safe for saving on disk."""
    name = os.path.basename(filename or "").strip()
    name = re.sub(r"[^\w.\- ]+", "_", name)
    name = re.sub(r"[\s_]+", "_", name).strip("._")
    if not name:
        return "document.pdf"
    if not name.lower().endswith(".pdf"):
        return f"{name}.pdf"
    stem = name[:-4].rstrip("_") or "document"
    return f"{stem[:100]}.pdf"


def get_file_hash(file_path: str | Path) -> str:
    """Return the SHA-256 hash of a file to detect duplicate PDF uploads."""
    sha = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            sha.update(chunk)
    return sha.hexdigest()


def clean_text(text: str) -> str:
    """Clean extra spaces/newlines while preserving Hindi, Sanskrit, and verse structure."""
    text = unicodedata.normalize("NFC", text or "")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\u00a0", " ").replace("\ufeff", "").replace("\u200b", "")
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    cleaned = "\n".join(lines)
    return re.sub(r"\n{3,}", "\n\n", cleaned).strip()


def extract_text_from_pdf(file_path: str | Path, max_size_mb: float = 25.0) -> dict:
    """Validate a PDF and extract text page-by-page while preserving page numbers."""
    path = Path(file_path)

    if not path.is_file():
        raise ValueError(f"File not found: {path}")
    if path.suffix.lower() != ".pdf":
        raise ValueError("Unsupported file format. Only .pdf files are allowed.")
    if path.stat().st_size == 0:
        raise ValueError("The PDF file is empty (0 bytes).")
    if path.stat().st_size > max_size_mb * 1024 * 1024:
        raise ValueError(f"File exceeds the {max_size_mb:.0f} MB size limit.")

    with open(path, "rb") as f:
        if b"%PDF-" not in f.read(1024):
            raise ValueError("Invalid PDF file (missing %PDF- signature).")

    doc = pymupdf.open(path)
    try:
        if doc.needs_pass:
            raise ValueError("Password-protected PDFs are not supported.")
        if len(doc) == 0:
            raise ValueError("This PDF has 0 pages.")

        pages = []
        total_images = 0
        total_chars = 0

        for i, page in enumerate(doc):
            raw_text = (page.get_text("text") or "").strip()
            cleaned = clean_text(raw_text)
            img_count = len(page.get_images(full=False))
            total_images += img_count
            total_chars += len(re.sub(r"\s+", "", cleaned))

            pages.append({
                "page_number": i + 1,
                "raw_text": raw_text,
                "cleaned_text": cleaned,
                "is_empty": len(cleaned.strip()) == 0,
            })
    finally:
        doc.close()

    if total_images > 0 and total_chars < 30:
        raise ValueError("This looks like a scanned/image PDF. OCR is required to read it.")
    if total_chars < 10:
        raise ValueError("No readable text was found in this PDF.")

    return {
        "document_id": uuid.uuid4().hex[:12],
        "filename": sanitize_filename(path.name),
        "file_hash": get_file_hash(path),
        "total_pages": len(pages),
        "pages": pages,
    }


if __name__ == "__main__":
    sample = Path(__file__).parent / "pdfs" / "bhagavad_gita_sample.pdf"
    if sample.exists():
        result = extract_text_from_pdf(sample)
        print(f"Loaded: {result['filename']} ({result['total_pages']} pages)")
        print(result["pages"][0]["cleaned_text"][:300])
    else:
        print("Put a PDF in pdfs/ to test extraction.")
