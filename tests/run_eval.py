"""Evaluation script for retrieval relevance and answer grounding."""

import json
import sys
import tempfile
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from llm import LLMError, get_llm_config
from rag import ask_rag, process_pdf, retrieve_relevant_chunks
from tests.sample_pdfs import (
    create_bhagavad_gita_sample_pdf,
    create_multilingual_hindi_pdf,
    create_normal_pdf,
)


def run_evaluation(run_live_llm: bool = False) -> dict:
    dataset = json.loads((Path(__file__).parent / "eval_data.json").read_text(encoding="utf-8"))

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        pdf_dir, up_dir, st_dir = tmp / "pdfs", tmp / "uploads", tmp / "storage"

        doc_map = {
            "gita": process_pdf(create_bhagavad_gita_sample_pdf(pdf_dir), upload_dir=up_dir, storage_dir=st_dir)["document"]["document_id"],
            "multilingual": process_pdf(create_multilingual_hindi_pdf(pdf_dir), upload_dir=up_dir, storage_dir=st_dir)["document"]["document_id"],
            "normal": process_pdf(create_normal_pdf(pdf_dir), upload_dir=up_dir, storage_dir=st_dir)["document"]["document_id"],
        }

        in_scope_total = hit_1 = hit_3 = out_pass = out_total = 0

        print("\n=== PART A: RETRIEVAL RELEVANCE EVALUATION ===")
        for item in dataset:
            ret = retrieve_relevant_chunks(item["question"], doc_map[item["document"]], top_k=3, storage_dir=st_dir)
            results = ret["results"]

            if item["category"] == "out_of_scope":
                out_total += 1
                if not results:
                    out_pass += 1
                print(f"[{item['id']}] OUT-OF-SCOPE | top_raw={ret['top_raw_score']} | {'PASS' if not results else 'FAIL'}")
                continue

            in_scope_total += 1
            rank = None
            for idx, r in enumerate(results, 1):
                c = r["chunk"]
                if (
                    item["expected_page"] in c["page_numbers"]
                    and (item["expected_chapter"] is None or c["chapter"] == item["expected_chapter"])
                    and (item["expected_verse"] is None or c["verse"] == item["expected_verse"])
                ):
                    rank = idx
                    break

            if rank == 1:
                hit_1 += 1
            if rank is not None:
                hit_3 += 1
            print(f"[{item['id']}] {item['category']} | rank={rank} | {'PASS' if rank else 'FAIL'}")

        print(f"\nSummary: Hit@1={hit_1}/{in_scope_total}, Hit@3={hit_3}/{in_scope_total}, Out-of-scope={out_pass}/{out_total}")

        if run_live_llm and get_llm_config()["api_key_configured"]:
            for item in dataset[:2]:
                try:
                    ans = ask_rag(item["question"], doc_map[item["document"]], storage_dir=st_dir)
                    print(f"[{item['id']}] verification={ans['verification']['status']}")
                except LLMError as exc:
                    print(f"[{item['id']}] Live LLM skipped: {exc}")
        elif run_live_llm:
            print("=== PART B: SKIPPED (No GEMINI_API_KEY configured in .env) ===")

        return {"hit_1": hit_1, "hit_3": hit_3, "total": in_scope_total, "out_pass": out_pass}


if __name__ == "__main__":
    run_evaluation(run_live_llm=True)
