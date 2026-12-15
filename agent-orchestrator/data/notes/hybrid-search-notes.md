# Hybrid Search Best Practices

Notes from setting up a hybrid retrieval pipeline (vector + BM25).

## Practice 1 — Fuse ranks, not raw scores

Cosine similarity and BM25 scores live on different scales, so never average
them directly. Use Reciprocal Rank Fusion with k=60: score = w / (60 + rank).
RRF only uses rank position, which makes it robust across corpora and is what
Lucene and OpenSearch ship by default.

## Practice 2 — Bias alpha to the query style

Alpha controls the vector-vs-BM25 weight. Use alpha around 0.6 for natural
language questions, and drop toward 0.3 when queries are full of exact
identifiers such as error codes, part numbers, or policy IDs.

## Practice 3 — Evaluate retrieval separately from generation

Measure recall@k and MRR for the retriever on its own, before judging answers.
A perfect LLM cannot cite a chunk that was never retrieved, so end-to-end
answer scoring alone hides retrieval failures.

## Bonus — chunking is part of retrieval quality

Keep chunks around 500 characters with 60 overlap. Oversized chunks dilute
embeddings; undersized chunks lose the context needed to answer.
