"""CLI demo for the doc_qa OCR + RAG pipeline.

Usage:
    # Mock mode — no API key needed, uses ScriptedLLM for the answer step
    python examples/run_doc_qa.py document.pdf
    python examples/run_doc_qa.py report.docx notes.txt

    # Ask a specific question (non-interactively)
    python examples/run_doc_qa.py document.pdf --ask "What is the total revenue?"

    # Live mode — uses Leo doc_qa agent for answer generation
    python examples/run_doc_qa.py --live document.pdf

    # Live mode with a one-shot question
    python examples/run_doc_qa.py --live document.pdf --ask "Summarise the key findings"

In mock mode the retrieval and chunking are real (MiniLM embeddings), but the
LLM answer step returns a stub string so no network calls are made.

Live mode requires:
  - LEO_SUBSCRIPTION_KEY
  - LEO_DOC_QA_AGENT_ID

Set these in .env (see .env.example).

Supported file types: .pdf, .docx, .doc, .txt, .md, .rst
OCR note: scanned PDFs trigger pytesseract as a fallback. This requires the
  Tesseract binary: https://github.com/tesseract-ocr/tesseract
  OCR is NOT needed for native (text-based) PDFs.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

# Auto-load .env before anything reads env vars
from dotenv import load_dotenv
load_dotenv()

from techathon.doc_qa import DocQAAgent, DocQAStore
from techathon.llm import ScriptedLLM


async def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="run_doc_qa",
        description="Ingest documents and run context-aware Q&A via the RAG pipeline.",
    )
    parser.add_argument("files", nargs="+", metavar="FILE", help="Documents to ingest")
    parser.add_argument("--live", action="store_true", help="Use Leo agent for answers (requires LEO_* env vars)")
    parser.add_argument("--ask", metavar="QUESTION", help="Ask a single question and exit")
    parser.add_argument("--top-k", type=int, default=5, metavar="K", help="Chunks to retrieve per query (default 5)")
    args = parser.parse_args(argv)

    # ---------------------------------------------------------------
    # Ingest
    # ---------------------------------------------------------------
    store = DocQAStore()
    for filepath in args.files:
        path = Path(filepath)
        if not path.exists():
            print(f"[error] File not found: {path}", file=sys.stderr)
            sys.exit(1)
        print(f"Ingesting {path.name} ...", end=" ", flush=True)
        n = store.ingest(path)
        print(f"{n} chunks")

    print(
        f"\nStore ready: {store.document_count} document(s), {store.chunk_count} total chunks\n"
    )

    # ---------------------------------------------------------------
    # Build agent
    # ---------------------------------------------------------------
    if args.live:
        agent = DocQAAgent(store, top_k=args.top_k)
        print("[live mode] Using LeoAgentClient for answer generation\n")
    else:
        stub_llm = ScriptedLLM({"output": "[mock] Answer generation stubbed — use --live for real answers."})
        agent = DocQAAgent(store, llm=stub_llm, top_k=args.top_k)
        print("[mock mode] Retrieval is live (MiniLM embeddings); answer step is stubbed.\n")

    # ---------------------------------------------------------------
    # Q&A
    # ---------------------------------------------------------------
    if args.ask:
        await _ask_and_print(agent, store, args.ask)
        return

    # Interactive loop
    print("Interactive Q&A — type your question and press Enter. Ctrl-C or empty line to quit.\n")
    try:
        while True:
            try:
                question = input("Question: ").strip()
            except EOFError:
                break
            if not question:
                break
            await _ask_and_print(agent, store, question)
            print()
    except KeyboardInterrupt:
        print("\nBye.")


async def _ask_and_print(agent: DocQAAgent, store: DocQAStore, question: str) -> None:
    chunks = store.retrieve(question, top_k=agent._top_k)
    print(f"\nRetrieved {len(chunks)} chunk(s):")
    for i, chunk in enumerate(chunks, 1):
        loc = chunk.source
        if chunk.page is not None:
            loc += f" p.{chunk.page}"
        preview = chunk.text[:120].replace("\n", " ")
        print(f"  [{i}] {loc}: {preview}...")

    print("\nGenerating answer ...")
    answer = await agent.answer(question)
    print(f"\nAnswer:\n{answer}\n")


if __name__ == "__main__":
    asyncio.run(main())
