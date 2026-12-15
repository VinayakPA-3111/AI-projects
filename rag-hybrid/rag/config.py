"""Central configuration for the RAG pipeline."""

from __future__ import annotations

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"          # documents to ingest (drop .md/.txt here)
DB_DIR = BASE_DIR / "chroma_db"       # persistent vector store
CHUNKS_FILE = DB_DIR / "chunks.json"  # chunk texts for BM25 (kept in sync with Chroma)

# models (all local via Ollama)
OLLAMA_BASE = "http://localhost:11434"
EMBED_MODEL = "nomic-embed-text"
CHAT_MODEL = "llama3.2:3b"

# chunking
CHUNK_SIZE = 500
CHUNK_OVERLAP = 60

# retrieval
TOP_K = 5            # final fused results
SEARCH_DEPTH = 20    # candidates pulled from each retriever before fusion
ALPHA = 0.6          # 0..1 → weight of vector rank vs BM25 rank in fusion
RRF_K = 60           # standard RRF constant (used by Lucene/ES)

# collection
COLLECTION = "knowledge_base"
