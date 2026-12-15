# Hybrid Search: Vector + BM25 with Reciprocal Rank Fusion

Hybrid search combines two fundamentally different retrieval methods so that
each covers the other's weakness.

## The two retrievers

**Vector (semantic) search** embeds text into a dense vector space using a model
like `nomic-embed-text`, then ranks chunks by cosine similarity to the query
embedding. It understands meaning: a query for "pricing information" can match a
chunk that only says "what does it cost?". Its weakness: it often misses exact
identifiers, rare terms, and acronyms like "SKU-4471" or "RRF".

**BM25 (lexical) search** is a probabilistic bag-of-words ranker from the
Okapi family. It rewards term frequency with diminishing returns (a term
appearing 10x is not 10x more relevant) and penalizes very common terms via
inverse document frequency. Its weakness: zero semantic understanding —
synonyms and reworded queries score zero.

## Why fuse ranks instead of scores?

Cosine similarity lives in [-1, 1] (usually 0.7-0.99 in practice) while BM25
scores are unbounded and depend on corpus size. Weighted averaging of raw
scores requires constant tuning per corpus. **Reciprocal Rank Fusion (RRF)**
sidesteps this by using only rank position:

    score(d) = sum over lists of  w / (k + rank(d))

where `k = 60` is the standard constant (from the original Cormack et al.
paper and used by Lucene/OpenSearch). k=60 dampens the gap between rank 1 and
rank 2 so a document ranked #1 in one list doesn't automatically dominate a
document ranked #2 in both lists.

## Tuning alpha

The fusion weight `alpha` controls how much we trust semantic vs lexical
ranking. alpha=0.6 slightly favors semantic search, which suits natural-language
questions. Lower it toward 0.3 for corpora full of exact identifiers, error
codes, part numbers, or legal citations.

## Failure modes to know for interviews

- **Vocabulary mismatch** breaks BM25; **embedding drift** (domain jargon the
  embedder never saw) breaks vector search. Hybrid mitigates both.
- **Chunking** affects both retrievers: oversized chunks dilute embeddings and
  BM25 term statistics; undersized chunks lose context needed to answer.
- **Evaluation:** always measure retrieval (recall@k, MRR) separately from
  generation — a perfect LLM cannot cite a chunk that was never retrieved.
