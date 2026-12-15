# Retrieval-Augmented Generation (RAG) Basics

RAG (Retrieval-Augmented Generation) grounds a language model in external
knowledge at query time instead of relying on what the model memorized during
training. This dramatically reduces hallucination and lets you update the
knowledge base without retraining.

## The pipeline

1. **Ingestion:** load documents (PDF, Markdown, HTML), clean them, and split
   them into chunks. Chunk size 400-800 characters with 10-15% overlap is a
   common starting point.
2. **Indexing:** embed each chunk with a sentence embedding model and store
   the vectors in a vector database such as ChromaDB, Qdrant, or pgvector.
   Keep the raw text alongside for the generation step.
3. **Retrieval:** embed the user query, run nearest-neighbor search, and take
   the top-k chunks (typically k = 4 to 10).
4. **Generation:** stuff the chunks into the prompt as context and ask the
   model to answer only from that context, with citations.

## Why grounding matters

A bare LLM answers from parametric memory: it cannot know your private
documents, last week's data, or anything after its training cutoff. RAG
replaces "what do you remember?" with "what does your knowledge base say?" —
which is auditable, citable, and updatable.

## Evaluation

Split evaluation into two stages:

- **Retrieval quality:** recall@k (was the needed chunk in the top-k?),
  mean reciprocal rank (how high was it?), and context precision (how much
  of the retrieved context was actually relevant?).
- **Generation quality:** faithfulness (is every claim supported by the
  context?), answer relevance, and correct citation.

Tools like RAGAS formalize these metrics. Never evaluate end-to-end answers
alone — a fluent wrong answer hides a retrieval failure.

## Common failure modes

- **Lost in the middle:** models attend most to the start and end of long
  contexts; put the most important chunk first or last.
- **Chunk without context:** a chunk cut mid-sentence may embed poorly and
  read unnaturally in the prompt — overlap fixes this.
- **Query-document mismatch:** users ask short questions while documents are
  written as prose; query rewriting or HyDE (Hypothetical Document Embeddings)
  bridges the gap.
