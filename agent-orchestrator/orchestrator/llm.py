"""LLM factory — one ChatOllama instance shared by all agents."""

from __future__ import annotations

import logging

from langchain_ollama import ChatOllama

log = logging.getLogger("orchestrator.llm")


def get_llm(
    model: str = "llama3.2:3b",
    base_url: str = "http://localhost:11434",
    temperature: float = 0,
    timeout: float = 60.0,
) -> ChatOllama:
    """Build ChatOllama, tolerating the timeout kwarg rename across versions."""
    for kw in ("request_timeout", "timeout"):
        try:
            return ChatOllama(
                model=model,
                base_url=base_url,
                temperature=temperature,
                **{kw: timeout},
            )
        except TypeError as exc:
            log.debug("kwarg %s not supported: %s", kw, exc)
    return ChatOllama(model=model, base_url=base_url, temperature=temperature)
