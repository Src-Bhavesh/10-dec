"""Simple local vector store using NumPy (.npy) for embeddings and JSON for metadata."""

import json
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")


def _resolve_dir(env_name: str, default_name: str) -> Path:
    p = Path(os.getenv(env_name, default_name))
    return p if p.is_absolute() else BASE_DIR / p


DEFAULT_STORAGE_DIR = _resolve_dir("STORAGE_DIR", "storage")
DEFAULT_UPLOAD_DIR = _resolve_dir("UPLOAD_DIR", "uploads")


def _load_registry(storage_dir: Path) -> dict:
    reg_file = storage_dir / "documents.json"
    if not reg_file.exists():
        return {}
    return json.loads(reg_file.read_text(encoding="utf-8"))


def _save_registry(registry: dict, storage_dir: Path) -> None:
    storage_dir.mkdir(parents=True, exist_ok=True)
    reg_file = storage_dir / "documents.json"
    reg_file.write_text(json.dumps(registry, ensure_ascii=False, indent=2), encoding="utf-8")


def find_by_hash(file_hash: str, storage_dir: Path = DEFAULT_STORAGE_DIR) -> dict | None:
    """Return existing document metadata if this PDF hash was already processed."""
    for doc in _load_registry(Path(storage_dir)).values():
        if doc.get("file_hash") == file_hash:
            return doc
    return None


def list_documents(storage_dir: Path = DEFAULT_STORAGE_DIR) -> list[dict]:
    """List all stored documents, newest first."""
    docs = list(_load_registry(Path(storage_dir)).values())
    docs.sort(key=lambda d: d.get("uploaded_at", ""), reverse=True)
    return docs


def get_document(document_id: str, storage_dir: Path = DEFAULT_STORAGE_DIR) -> dict | None:
    """Return metadata for one document ID, or None if not found."""
    return _load_registry(Path(storage_dir)).get(document_id)


def save_document(
    doc_meta: dict,
    chunks: list[dict],
    embeddings: np.ndarray,
    storage_dir: Path = DEFAULT_STORAGE_DIR,
) -> dict:
    """Save chunks (JSON) and embeddings (NumPy .npy) for one document."""
    st_dir = Path(storage_dir)
    st_dir.mkdir(parents=True, exist_ok=True)
    doc_id = doc_meta["document_id"]

    vectors = np.asarray(embeddings, dtype=np.float32)
    if len(chunks) != vectors.shape[0]:
        raise ValueError("Number of chunks must match number of embedding vectors.")

    (st_dir / f"{doc_id}_chunks.json").write_text(
        json.dumps(chunks, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    np.save(st_dir / f"{doc_id}_embeddings.npy", vectors)

    saved_meta = {
        **doc_meta,
        "chunk_count": len(chunks),
        "embedding_dim": int(vectors.shape[1]) if vectors.ndim == 2 and vectors.shape[0] > 0 else 0,
        "uploaded_at": datetime.now(timezone.utc).isoformat(),
    }
    registry = _load_registry(st_dir)
    registry[doc_id] = saved_meta
    _save_registry(registry, st_dir)
    return saved_meta


def load_document(
    document_id: str,
    storage_dir: Path = DEFAULT_STORAGE_DIR,
) -> tuple[dict, list[dict], np.ndarray]:
    """Load metadata, chunks, and embedding matrix for a single document."""
    st_dir = Path(storage_dir)
    doc_meta = get_document(document_id, st_dir)
    if not doc_meta:
        raise FileNotFoundError(f"Document '{document_id}' not found.")

    chunks_file = st_dir / f"{document_id}_chunks.json"
    emb_file = st_dir / f"{document_id}_embeddings.npy"
    if not chunks_file.exists() or not emb_file.exists():
        raise FileNotFoundError(f"Data files for '{document_id}' are missing.")

    chunks = json.loads(chunks_file.read_text(encoding="utf-8"))
    embeddings = np.load(emb_file)
    return doc_meta, chunks, embeddings


def delete_document(
    document_id: str,
    storage_dir: Path = DEFAULT_STORAGE_DIR,
) -> bool:
    """Delete a document's metadata, chunks, embeddings, and stored PDF file."""
    st_dir = Path(storage_dir)
    registry = _load_registry(st_dir)
    doc_meta = registry.pop(document_id, None)
    if not doc_meta:
        return False

    _save_registry(registry, st_dir)
    for path in (
        st_dir / f"{document_id}_chunks.json",
        st_dir / f"{document_id}_embeddings.npy",
        Path(doc_meta.get("stored_path", "")),
    ):
        if path.is_file():
            path.unlink()
    return True
