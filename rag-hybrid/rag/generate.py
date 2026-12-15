"""Grounded answer generation: context + strict prompt + inline citations."""

from __future__ import annotations

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_ollama import ChatOllama

from . import config as C
from .hybrid import Hit, HybridRetriever

SYSTEM_PROMPT = """You are a precise assistant answering strictly from the provided context.

Rules:
1. Use ONLY the facts in the context. Never use outside knowledge.
2. Cite supporting chunks inline like [1], [2].
3. If the answer is not in the context, reply exactly:
   "I don't know — not in the knowledge base."
4. Be concise: max 4 sentences unless asked for detail."""


def build_context(hits: list[Hit]) -> str:
    return "\n\n".join(
        f"[{i + 1}] (source: {h.source})\n{h.text}" for i, h in enumerate(hits)
    )


def answer(
    query: str,
    retriever: HybridRetriever | None = None,
    k: int = C.TOP_K,
    show_context: bool = False,
) -> tuple[str, list[Hit]]:
    """Retrieve → generate. Returns (answer_text, hits)."""
    retriever = retriever or HybridRetriever()
    hits = retriever.retrieve(query, k=k)

    if show_context:
        print("\nRETRIEVED CHUNKS (fused ranking):")
        for i, h in enumerate(hits, 1):
            print(
                f"  [{i}] score={h.score:.4f} vec_rank={h.vec_rank} "
                f"bm25_rank={h.bm25_rank} <- {h.source}"
            )

    context = build_context(hits)
    llm = ChatOllama(model=C.CHAT_MODEL, base_url=C.OLLAMA_BASE, temperature=0)

    response = llm.invoke(
        [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(
                content=(
                    f"Context:\n{context}\n\n"
                    f"Question: {query}\n\nAnswer:"
                )
            ),
        ]
    )
    text = response.content if isinstance(response.content, str) else str(response.content)
    return text.strip(), hits
