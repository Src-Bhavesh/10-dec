"""Automated unit and Flask API tests for the simplified Day 9 RAG pipeline."""

import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import requests

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app import create_app
from llm import LLMError, generate_answer
from pdf_processor import extract_text_from_pdf, sanitize_filename
from prompts import build_system_prompt, build_user_prompt
from rag import (
    ask_rag,
    chunk_document_pages,
    detect_chapter_verse,
    process_pdf,
    retrieve_relevant_chunks,
    verify_citations,
)
from tests.sample_pdfs import generate_all_sample_pdfs
from vector_store import delete_document, list_documents, load_document


class TestPDFProcessing(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp_root = tempfile.TemporaryDirectory()
        cls.pdfs = generate_all_sample_pdfs(Path(cls.tmp_root.name) / "pdfs")

    @classmethod
    def tearDownClass(cls):
        cls.tmp_root.cleanup()

    def test_sanitize_filename(self):
        self.assertEqual(sanitize_filename("../../etc/passwd"), "passwd.pdf")
        self.assertEqual(sanitize_filename("Bhagavad Gita (2025).pdf"), "Bhagavad_Gita_2025.pdf")
        self.assertEqual(sanitize_filename(""), "document.pdf")

    def test_valid_pdfs_extract_cleanly(self):
        gita = extract_text_from_pdf(self.pdfs["gita"])
        self.assertEqual(gita["total_pages"], 4)
        self.assertIn("कर्मण्येवाधिकारस्ते", gita["pages"][1]["cleaned_text"])

        hindi = extract_text_from_pdf(self.pdfs["multilingual"])
        self.assertIn("क्रोध", hindi["pages"][0]["cleaned_text"])

    def test_invalid_empty_and_scanned_pdfs_rejected(self):
        for key, expected_msg in [("scanned", "OCR"), ("empty", "No readable text"), ("invalid_fake", "Invalid PDF")]:
            with self.assertRaises(ValueError) as ctx:
                extract_text_from_pdf(self.pdfs[key])
            self.assertIn(expected_msg, str(ctx.exception))


class TestChunkingAndRetrieval(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp_root = tempfile.TemporaryDirectory()
        base = Path(cls.tmp_root.name)
        cls.pdfs = generate_all_sample_pdfs(base / "pdfs")
        cls.up_dir, cls.st_dir = base / "uploads", base / "storage"
        cls.gita_doc = process_pdf(cls.pdfs["gita"], upload_dir=cls.up_dir, storage_dir=cls.st_dir)["document"]
        cls.norm_doc = process_pdf(cls.pdfs["normal"], upload_dir=cls.up_dir, storage_dir=cls.st_dir)["document"]
        cls.hindi_doc = process_pdf(cls.pdfs["multilingual"], upload_dir=cls.up_dir, storage_dir=cls.st_dir)["document"]

    @classmethod
    def tearDownClass(cls):
        cls.tmp_root.cleanup()

    def test_verse_detection_and_chunking(self):
        self.assertEqual(detect_chapter_verse("Regular sentence."), (None, None))
        self.assertEqual(detect_chapter_verse("Chapter 2, Verse 47"), (2, 47))
        self.assertEqual(detect_chapter_verse("॥ २-४७ ॥"), (2, 47))

        doc = extract_text_from_pdf(self.pdfs["gita"])
        chunks = chunk_document_pages(doc)
        self.assertEqual([(c["chapter"], c["verse"]) for c in chunks], [(2, 7), (2, 47), (2, 62), (2, 63), (6, 35)])

    def test_duplicate_and_alignment(self):
        _, chunks, emb = load_document(self.gita_doc["document_id"], storage_dir=self.st_dir)
        self.assertEqual(len(chunks), emb.shape[0])

        dup = process_pdf(self.pdfs["gita"], upload_dir=self.up_dir, storage_dir=self.st_dir)
        self.assertTrue(dup["already_exists"])

    def test_semantic_and_hindi_retrieval_and_isolation(self):
        r1 = retrieve_relevant_chunks("How can I overcome fear of failure?", self.gita_doc["document_id"], top_k=2, storage_dir=self.st_dir)
        self.assertEqual(r1["results"][0]["chunk"]["verse"], 47)

        r2 = retrieve_relevant_chunks("क्रोध को कैसे शांत करें?", self.hindi_doc["document_id"], top_k=1, storage_dir=self.st_dir)
        self.assertEqual(r2["results"][0]["chunk"]["page_number"], 1)

        r_out = ask_rag("What is the boiling point of liquid nitrogen on Mars?", self.gita_doc["document_id"], storage_dir=self.st_dir)
        self.assertFalse(r_out["grounded"])
        self.assertEqual(r_out["sources"], [])

    def test_delete_document(self):
        res = process_pdf(self.pdfs["injection"], upload_dir=self.up_dir, storage_dir=self.st_dir)
        doc_id = res["document"]["document_id"]
        self.assertTrue(delete_document(doc_id, storage_dir=self.st_dir))
        self.assertNotIn(doc_id, [d["document_id"] for d in list_documents(self.st_dir)])


class TestLLMAndCitationsAndAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp_root = tempfile.TemporaryDirectory()
        base = Path(cls.tmp_root.name)
        cls.pdfs = generate_all_sample_pdfs(base / "pdfs")
        cls.app = create_app(storage_dir=base / "api_st", upload_dir=base / "api_up")
        cls.client = cls.app.test_client()

    @classmethod
    def tearDownClass(cls):
        cls.tmp_root.cleanup()

    def test_llm_errors_and_prompt_security(self):
        with patch.dict("os.environ", {"GEMINI_API_KEY": ""}, clear=False):
            with self.assertRaises(LLMError) as ctx:
                generate_answer("sys", "usr")
            self.assertEqual(ctx.exception.status_code, 503)

        with patch.dict("os.environ", {"GEMINI_API_KEY": "fake"}, clear=False):
            for code, err_type in [(401, "invalid_credentials"), (429, "rate_limit"), (404, "model_unavailable")]:
                resp = MagicMock(status_code=code)
                with patch("llm.requests.post", return_value=resp):
                    with self.assertRaises(LLMError) as ctx:
                        generate_answer("sys", "usr")
                    self.assertEqual(ctx.exception.error_type, err_type)

            with patch("llm.requests.post", side_effect=requests.Timeout("timeout")):
                with self.assertRaises(LLMError) as ctx:
                    generate_answer("sys", "usr")
                self.assertEqual(ctx.exception.error_type, "timeout")

        self.assertIn("untrusted data", build_system_prompt(False))
        prompt = build_user_prompt("q", [{"source_id": "S1", "chunk": {"filename": "a.pdf", "page_label": "Page 1", "original_text": "hi"}}])
        self.assertIn("<document_excerpt", prompt)

    def test_citation_verification(self):
        fake_chunks = [{"source_id": "S1", "similarity_score": 0.6, "chunk": {
            "chunk_id": "c0", "document_id": "d1", "filename": "g.pdf",
            "page_number": 2, "page_numbers": [2], "page_label": "Page 2",
            "chapter": 2, "verse": 47, "original_text": "You have a right to perform your prescribed action alone."
        }}]
        _, _, ok_rep = verify_citations('As stated: "You have a right to perform your prescribed action alone." [S1]', fake_chunks)
        self.assertEqual(ok_rep["status"], "verified")

        cleaned, _, bad_rep = verify_citations('See Page 99 [S99] "Made up quote that is not in the PDF."', fake_chunks)
        self.assertEqual(bad_rep["status"], "unverified")
        self.assertIn("[unverified citation removed: S99]", cleaned)

    def test_flask_api_flow(self):
        self.assertEqual(self.client.get("/api/health").status_code, 200)
        self.assertEqual(self.client.post("/api/upload", data={"file": (io.BytesIO(b"x"), "a.txt")}).status_code, 400)

        with open(self.pdfs["scanned"], "rb") as f:
            self.assertEqual(self.client.post("/api/upload", data={"file": (f, "scan.pdf")}).status_code, 422)

        with open(self.pdfs["gita"], "rb") as f:
            up = self.client.post("/api/upload", data={"file": (f, "bhagavad_gita_sample.pdf")})
        self.assertEqual(up.status_code, 201)
        doc_id = up.get_json()["document"]["document_id"]

        pdf_resp = self.client.get(f"/api/documents/{doc_id}/file")
        self.assertEqual(pdf_resp.status_code, 200)
        pdf_resp.close()

        with patch("rag.generate_answer", return_value={"text": "Focus on your duty [S1].", "model": "gemini-2.5-flash"}):
            chat = self.client.post("/api/chat", json={"document_id": doc_id, "question": "How can I overcome fear of failure?"})
        self.assertEqual(chat.status_code, 200)
        self.assertTrue(chat.get_json()["sources"])

        self.assertEqual(self.client.post("/api/chat/clear").status_code, 200)
        self.assertEqual(self.client.delete(f"/api/documents/{doc_id}").status_code, 200)


if __name__ == "__main__":
    unittest.main(verbosity=2)
