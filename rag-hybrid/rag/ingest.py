"""Document loading, chunking, embedding, and storage.

Ingestion writes to two stores that must stay in sync:
  1. ChromaDB  — vector search (embeddings via Ollama/nomic-embed-text)
  2. chunks.json — plain chunk texts used to build the in-memory BM25 index
Chunk ids are identical in both (e.g. "hybrid-search.md::3") so results can be fused.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import chromadb
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from . import config as C

log = logging.getLogger("rag.ingest")

DOC_SUFFIXES = {".md", ".txt"}


def load_documents(data_dir: Path | str = C.DATA_DIR) -> list[dict]:
    docs = []
    for path in sorted(Path(data_dir).rglob("*")):
        if path.suffix.lower() not in DOC_SUFFIXES or not path.is_file():
            continue
        text = path.read_text(encoding="utf-8", errors="ignore").strip()
        if text:
            docs.append({"text": text, "source": path.name})
    if not docs:
        raise FileNotFoundError(f"No .md/.txt documents found in {data_dir}")
    return docs


def split_documents(docs: list[dict]) -> list[dict]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=C.CHUNK_SIZE,
        chunk_overlap=C.CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = []
    for doc in docs:
        for i, piece in enumerate(splitter.split_text(doc["text"])):
            piece = piece.strip()
            if piece:
                chunks.append(
                    {"id": f"{doc['source']}::{i}", "text": piece, "source": doc["source"]}
                )
    return chunks


def _embedder() -> OllamaEmbeddings:
    return OllamaEmbeddings(model=C.EMBED_MODEL, base_url=C.OLLAMA_BASE)


def ingest(
    data_dir: Path | str = C.DATA_DIR,
    db_dir: Path | str = C.DB_DIR,
    overwrite: bool = True,
) -> list[dict]:
    """Index documents into Chroma + chunks.json. Returns the chunk list."""
    docs = load_documents(data_dir)
    chunks = split_documents(docs)
    log.info("ingesting %d docs -> %d chunks", len(docs), len(chunks))

    texts = [c["text"] for c in chunks]
    embeddings = _embedder().embed_documents(texts)

    client = chromadb.PersistentClient(path=str(db_dir))
    if overwrite:
        try:
            client.delete_collection(C.COLLECTION)
        except Exception:
            pass
    collection = client.get_or_create_collection(
        C.COLLECTION, metadata={"hnsw:space": "cosine"}
    )
    collection.upsert(
        ids=[c["id"] for c in chunks],
        documents=texts,
        embeddings=embeddings,
        metadatas=[{"source": c["source"]} for c in chunks],
    )

    db_path = Path(db_dir)
    db_path.mkdir(parents=True, exist_ok=True)
    (db_path / "chunks.json").write_text(
        json.dumps(chunks, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    log.info("indexed %d chunks into %s", collection.count(), db_path)
    return chunks


def is_indexed(db_dir: Path | str = C.DB_DIR) -> bool:
    db_path = Path(db_dir)
    return (db_path / "chunks.json").exists()
