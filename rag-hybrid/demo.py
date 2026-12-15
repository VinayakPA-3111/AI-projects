"""Demo: ingest (if needed) and ask questions against the hybrid RAG pipeline.

Usage:
    python demo.py                     # run bundled demo questions
    python demo.py "your question"     # ask your own
    python demo.py "RRF" --show-retrieval
    python demo.py --reingest          # rebuild the index
"""

from __future__ import annotations

import argparse
import logging
import sys

from rag import config as C
from rag.generate import answer
from rag.hybrid import HybridRetriever
from rag.ingest import ingest, is_indexed

DEMO_QUESTIONS = [
    "What is Reciprocal Rank Fusion and why is k=60?",
    "How do I install and set up Ollama?",
    "What is the difference between BM25 and vector search?",
]


def ensure_index(rebuild: bool = False) -> None:
    if rebuild or not is_indexed():
        print("Indexing documents (first run may take ~30s)...")
        chunks = ingest(overwrite=True)
        print(f"Indexed {len(chunks)} chunks.\n")
    else:
        print("Using existing index (pass --reingest to rebuild).\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Hybrid RAG demo")
    parser.add_argument("query", nargs="?", help="question to ask")
    parser.add_argument("--reingest", action="store_true", help="rebuild the index")
    parser.add_argument(
        "--show-retrieval", action="store_true", help="print ranked chunks + fusion scores"
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.WARNING)
    ensure_index(rebuild=args.reingest)

    retriever = HybridRetriever()
    print(
        f"Index: {len(retriever.chunks)} chunks | fusion: "
        f"alpha={retriever.alpha} rrf_k={retriever.rrf_k}\n"
    )

    queries = [args.query] if args.query else DEMO_QUESTIONS
    for q in queries:
        print(f"Q: {q}")
        try:
            text, _ = answer(
                q, retriever, show_context=args.show_retrieval
            )
        except Exception as exc:
            print(f"  ERROR: {exc}")
            print("  (Is Ollama running? Try: ollama serve)\n")
            sys.exit(1)
        print(f"A: {text}\n{'-' * 70}\n")


if __name__ == "__main__":
    main()
