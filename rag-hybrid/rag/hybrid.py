"""Hybrid retriever: Chroma vector search + BM25 lexical search fused with RRF.

Both retrievers rank the SAME chunk id space (chunks.json ids == Chroma ids),
so fusion is a simple rank-position merge:

    score(d) = alpha / (RRF_K + rank_vector(d)) + (1 - alpha) / (RRF_K + rank_bm25(d))

A chunk missing from one list simply gets no contribution from it.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import chromadb
from langchain_ollama import OllamaEmbeddings
from rank_bm25 import BM25Okapi

from . import config as C

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


@dataclass
class Hit:
    id: str
    text: str
    source: str
    score: float
    vec_rank: int | None  # 1-based rank from vector search (None = not in top-N)
    bm25_rank: int | None  # 1-based rank from BM25

    def __repr__(self) -> str:  # pragma: no cover - display helper
        return (
            f"[{self.id}] score={self.score:.4f} "
            f"(vec#{self.vec_rank}, bm25#{self.bm25_rank}) {self.text[:80]!r}"
        )


class HybridRetriever:
    def __init__(
        self,
        db_dir: Path | str = C.DB_DIR,
        alpha: float = C.ALPHA,
        rrf_k: int = C.RRF_K,
        search_depth: int = C.SEARCH_DEPTH,
    ):
        self.db_dir = Path(db_dir)
        chunks_file = self.db_dir / "chunks.json"
        if not chunks_file.exists():
            raise FileNotFoundError(
                "No index found — run `python demo.py --reingest` first."
            )
        self.chunks: list[dict] = json.loads(chunks_file.read_text(encoding="utf-8"))

        client = chromadb.PersistentClient(path=str(self.db_dir))
        self.collection = client.get_or_create_collection(C.COLLECTION)
        if self.collection.count() == 0:
            raise RuntimeError("Chroma collection is empty — re-ingest first.")

        self.embedder = OllamaEmbeddings(model=C.EMBED_MODEL, base_url=C.OLLAMA_BASE)
        self.bm25 = BM25Okapi([tokenize(c["text"]) for c in self.chunks])
        self.alpha = alpha
        self.rrf_k = rrf_k
        self.search_depth = search_depth

        # id -> index into self.chunks (ids are "source::n")
        self._id_to_idx = {c["id"]: i for i, c in enumerate(self.chunks)}

    # ------------------------------------------------------------------ search
    def _vector_ranks(self, query: str) -> dict[str, int]:
        """Run vector search; return {chunk_id: 1-based rank}."""
        embedding = self.embedder.embed_query(query)
        n = min(self.search_depth, self.collection.count())
        res = self.collection.query(
            query_embeddings=[embedding], n_results=n, include=["documents"]
        )
        ids = res["ids"][0]
        return {cid: rank for rank, cid in enumerate(ids, start=1)}

    def _bm25_ranks(self, query: str) -> dict[str, int]:
        """Run BM25; return {chunk_id: 1-based rank} (ties broken by corpus order)."""
        scores = self.bm25.get_scores(tokenize(query))
        order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
        top = [i for i in order[: self.search_depth] if scores[i] > 0]
        return {self.chunks[i]["id"]: rank for rank, i in enumerate(top, start=1)}

    def retrieve(self, query: str, k: int = C.TOP_K) -> list[Hit]:
        vec = self._vector_ranks(query)
        bm25 = self._bm25_ranks(query)

        candidates = set(vec) | set(bm25)
        fused: list[Hit] = []
        for cid in candidates:
            vr, br = vec.get(cid), bm25.get(cid)
            score = 0.0
            if vr is not None:
                score += self.alpha / (self.rrf_k + vr)
            if br is not None:
                score += (1.0 - self.alpha) / (self.rrf_k + br)
            idx = self._id_to_idx[cid]
            chunk = self.chunks[idx]
            fused.append(
                Hit(
                    id=cid,
                    text=chunk["text"],
                    source=chunk["source"],
                    score=score,
                    vec_rank=vr,
                    bm25_rank=br,
                )
            )

        fused.sort(key=lambda h: -h.score)
        return fused[:k]
