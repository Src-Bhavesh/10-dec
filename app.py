"""Simple Flask REST API for PDF upload, document management, and RAG chat."""

import os
import tempfile
from pathlib import Path

from dotenv import load_dotenv
from flask import Flask, jsonify, request, send_file

from llm import LLMError, get_llm_config
from rag import ask_rag, get_embedding_model_name, process_pdf
from vector_store import (
    DEFAULT_STORAGE_DIR,
    DEFAULT_UPLOAD_DIR,
    delete_document,
    get_document,
    list_documents,
)

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")


def create_app(storage_dir: Path | None = None, upload_dir: Path | None = None) -> Flask:
    app = Flask(__name__)
    st_dir = Path(storage_dir) if storage_dir else DEFAULT_STORAGE_DIR
    up_dir = Path(upload_dir) if upload_dir else DEFAULT_UPLOAD_DIR
    st_dir.mkdir(parents=True, exist_ok=True)
    up_dir.mkdir(parents=True, exist_ok=True)

    max_mb = float(os.getenv("MAX_UPLOAD_MB", "25"))
    app.config["MAX_CONTENT_LENGTH"] = int(max_mb * 1024 * 1024)
    conversations: dict[tuple[str, str], list[dict]] = {}

    allowed_origins = [o.strip() for o in os.getenv("CORS_ALLOWED_ORIGINS", "").split(",") if o.strip()]

    @app.after_request
    def add_cors(response):
        origin = request.headers.get("Origin")
        if origin and allowed_origins and ("*" in allowed_origins or origin in allowed_origins):
            response.headers["Access-Control-Allow-Origin"] = origin
            response.headers["Access-Control-Allow-Methods"] = "GET, POST, DELETE, OPTIONS"
            response.headers["Access-Control-Allow-Headers"] = "Content-Type"
        return response

    @app.get("/api/health")
    def health():
        return jsonify({
            "success": True,
            "status": "ok",
            "document_count": len(list_documents(st_dir)),
            "embedding_model": get_embedding_model_name(),
            "llm": get_llm_config(),
        })

    @app.post("/api/upload")
    def upload():
        if "file" not in request.files or not request.files["file"].filename:
            return jsonify({"success": False, "error": "Please attach a PDF file."}), 400

        file = request.files["file"]
        if Path(file.filename).suffix.lower() != ".pdf":
            return jsonify({"success": False, "error": "Only .pdf files are supported."}), 400

        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf", dir=str(up_dir)) as tmp:
                tmp_path = Path(tmp.name)
                file.save(tmp_path)

            res = process_pdf(tmp_path, original_filename=file.filename, upload_dir=up_dir, storage_dir=st_dir)
            code = 200 if res["already_exists"] else 201
            return jsonify({"success": True, **res}), code
        except ValueError as exc:
            status = 422 if "OCR" in str(exc) or "readable text" in str(exc) else 400
            return jsonify({"success": False, "error": str(exc)}), status
        finally:
            if tmp_path and tmp_path.exists():
                tmp_path.unlink()

    @app.get("/api/documents")
    def documents():
        docs = list_documents(st_dir)
        return jsonify({"success": True, "count": len(docs), "documents": docs})

    @app.get("/api/documents/<document_id>")
    def document_detail(document_id: str):
        doc = get_document(document_id, st_dir)
        if not doc:
            return jsonify({"success": False, "error": "Document not found."}), 404
        return jsonify({"success": True, "document": doc})

    @app.get("/api/documents/<document_id>/file")
    def document_file(document_id: str):
        doc = get_document(document_id, st_dir)
        if not doc or not Path(doc["stored_path"]).is_file():
            return jsonify({"success": False, "error": "PDF file not found."}), 404
        return send_file(Path(doc["stored_path"]).resolve(), mimetype="application/pdf")

    @app.delete("/api/documents/<document_id>")
    def remove_document(document_id: str):
        if not delete_document(document_id, st_dir):
            return jsonify({"success": False, "error": "Document not found."}), 404
        for key in [k for k in conversations if k[1] == document_id]:
            del conversations[key]
        return jsonify({"success": True, "document_id": document_id})

    @app.post("/api/chat")
    def chat():
        body = request.get_json(silent=True) or {}
        question = (body.get("question") or "").strip()
        document_id = (body.get("document_id") or "").strip()
        session_id = (body.get("session_id") or "default").strip()

        if not document_id or not question:
            return jsonify({"success": False, "error": "Both document_id and question are required."}), 400

        key = (session_id, document_id)
        try:
            res = ask_rag(question, document_id, history=conversations.get(key, []), storage_dir=st_dir)
        except FileNotFoundError as exc:
            return jsonify({"success": False, "error": str(exc)}), 404
        except LLMError as exc:
            return jsonify({"success": False, "error": str(exc), "error_type": exc.error_type}), exc.status_code

        for src in res["sources"]:
            src["pdf_url"] = f"/api/documents/{document_id}/file#page={src['page_number']}"

        history = conversations.setdefault(key, [])
        history.extend([{"role": "user", "content": question}, {"role": "assistant", "content": res["answer"]}])
        conversations[key] = history[-8:]

        return jsonify({**res, "session_id": session_id, "relevant_excerpts": res["sources"]})

    @app.post("/api/chat/clear")
    def clear_chat():
        conversations.clear()
        return jsonify({"success": True, "message": "Conversation cleared."})

    return app


app = create_app()

if __name__ == "__main__":
    app.run(
        host=os.getenv("FLASK_HOST", "127.0.0.1"),
        port=int(os.getenv("FLASK_PORT", "5000")),
        debug=os.getenv("FLASK_DEBUG", "false").lower() == "true",
    )
