# Project 2 — RAG Pipeline with Hybrid Search

A retrieval-augmented generation pipeline that answers questions **only from your documents**, using **hybrid search**: semantic vector search (ChromaDB + Ollama embeddings) fused with lexical BM25 search via **Reciprocal Rank Fusion (RRF)** — then grounded generation with inline citations.

## Architecture

```
            INGESTION                                QUERY TIME
  ┌──────────────────────────┐            ┌─────────────────────────────────┐
  │ docs/*.md|txt            │            │  "what is RRF?"                 │
  │   │ RecursiveCharacter-  │            │      │                          │
  │   │ TextSplitter (500/60)│            │      ├─► vector rank (Chroma/cosine)
  │   ▼                      │            │      ├─► BM25 rank (lexical)     │
  │ chunks.json (for BM25)   │            │      ▼                          │
  │   + embeddings ──► Chroma│            │  RRF fusion:                    │
  │     (nomic-embed-text)   │            │  score = α/(k+rank_vec)         │
  └──────────────────────────┘            │        + (1-α)/(k+rank_bm25)    │
                                          │      ▼ top-5 chunks             │
                                          │  prompt + context [1][2]...     │
                                          │      ▼                          │
                                          │  llama3.2 → cited answer        │
                                          └─────────────────────────────────┘
```

## Why hybrid search?

| | Vector only | BM25 only | **Hybrid** |
|---|---|---|---|
| Semantic match ("pricing cost charge") | ✅ | ❌ | ✅ |
| Exact match ("SKU-4471", "RRF") | ❌ often | ✅ | ✅ |
| Handles typos/synonyms | ✅ | ❌ | ✅ |

**RRF** fuses rankings without needing to calibrate two different score scales — it only cares about *rank position*: `score(d) = Σ_lists w / (60 + rank(d))`.

## Setup

```powershell
ollama pull nomic-embed-text    # embedding model (~270 MB)
ollama pull llama3.2:3b         # answer generation
pip install -r requirements.txt
```

## Usage

```powershell
python demo.py                                  # auto-ingests data/ on first run, asks demo questions
python demo.py --reingest                       # force re-index
python demo.py "your question here"             # ask your own
python demo.py "RRF" --show-retrieval           # inspect ranked chunks + fusion scores
```

Sample questions the bundled knowledge base answers:
- *"What is Reciprocal Rank Fusion and why is k=60?"*
- *"How do I set up Ollama on Windows?"*
- *"What's the difference between BM25 and vector search?"*

## Programmatic use

```python
from rag.hybrid import HybridRetriever
from rag.generate import answer

r = HybridRetriever()
hits = r.retrieve("hybrid search", k=5)     # -> [Hit(text, source, score, vec_rank, bm25_rank)]
text, hits = answer("hybrid search", r)      # -> cited answer + hits
```

## Project layout

```
rag-hybrid/
├── rag/
│   ├── config.py      # models, chunking, fusion constants
│   ├── ingest.py      # load → split → embed → store (Chroma + chunks.json)
│   ├── hybrid.py      # HybridRetriever: vector + BM25 + RRF fusion
│   └── generate.py    # grounded answer generation with citations
├── data/              # ← drop your own .md / .txt files here
├── demo.py
└── requirements.txt
```

## Interview talking points

- **Two-stage retrieve-then-generate:** retrieval quality bounds answer quality — garbage in, garbage out.
- **Chunking matters:** 500 chars w/ 60 overlap balances context vs precision; too big → noisy embedding, too small → lost meaning.
- **Why RRF over weighted-score blending?** Cosine scores and BM25 scores live on different scales; blending raw scores needs tuning per corpus. RRF uses only ranks → robust, standard (used in Elasticsearch/OpenSearch).
- **α (alpha)=0.6:** slight bias to semantic search, tunable per domain (legal/ID-heavy corpora → lower α).
- **Hallucination control:** prompt forces "answer only from context" + "I don't know" fallback + numbered citations for verifiability.
- **Extensions:** reranking (cross-encoder), metadata filters, chunk-parent retrieval, evaluation harness (RAGAS), async ingestion.
