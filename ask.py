"""Simple terminal interface to chat with your PDFs (like Day 8/ask.py)."""

from pathlib import Path
from dotenv import load_dotenv

from llm import LLMError, get_llm_config
from rag import ask_rag, process_pdf, retrieve_relevant_chunks
from vector_store import delete_document, list_documents

BASE_DIR = Path(__file__).parent
load_dotenv(BASE_DIR / ".env")


def main():
    docs = list_documents()
    active_id = docs[0]["document_id"] if docs else None
    history = []

    print("PDF RAG Chatbot — type 'exit' to stop.")
    print("Commands: upload <file>, docs, use <id>, search <question>, clear, delete <id>")
    print(f"Gemini key configured: {get_llm_config()['api_key_configured']}")
    if active_id:
        print(f"Active PDF: {docs[0]['filename']} ({active_id})")

    while True:
        raw = input("\nQuestion: ").strip()
        if not raw:
            continue
        if raw.lower() == "exit":
            break

        if raw.lower() == "clear":
            history.clear()
            print("Chat cleared.")
        elif raw.lower() == "docs":
            for d in list_documents():
                mark = "*" if d["document_id"] == active_id else " "
                print(f" {mark} [{d['document_id']}] {d['filename']} ({d['total_pages']} pages)")
        elif raw.lower().startswith("upload "):
            target = Path(raw[7:].strip().strip("'\""))
            if not target.exists() and (BASE_DIR / "pdfs" / target.name).exists():
                target = BASE_DIR / "pdfs" / target.name
            try:
                res = process_pdf(target)
                active_id = res["document"]["document_id"]
                history.clear()
                print(f"{res['message']} Active ID: {active_id}")
            except Exception as exc:
                print(f"Upload error: {exc}")
        elif raw.lower().startswith("use "):
            active_id = raw[4:].strip()
            history.clear()
            print(f"Switched to {active_id}")
        elif raw.lower().startswith("delete "):
            target_id = raw[7:].strip()
            print("Deleted." if delete_document(target_id) else "Not found.")
        elif raw.lower().startswith("search "):
            if not active_id:
                print("Upload a PDF first.")
                continue
            hits = retrieve_relevant_chunks(raw[7:], active_id)
            for h in hits["results"]:
                print(f"\n[{h['source_id']}] score={h['similarity_score']} | {h['chunk']['page_label']}")
                print(h["chunk"]["original_text"][:300])
        else:
            if not active_id:
                print("Upload a PDF first: upload pdfs/bhagavad_gita_sample.pdf")
                continue
            try:
                res = ask_rag(raw, active_id, history=history)
                print("\nAnswer:\n", res["answer"])
                print("\nSources:", [f"{s['source_id']} ({s['page_label']})" for s in res["sources"]])
                history.append({"role": "user", "content": raw})
                history.append({"role": "assistant", "content": res["answer"]})
            except LLMError as exc:
                print(f"LLM Error: {exc} (Tip: try 'search {raw}' for offline retrieval)")


if __name__ == "__main__":
    main()
