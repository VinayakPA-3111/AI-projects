"""Provider adapters — each wraps one LLM endpoint behind a common interface."""

from __future__ import annotations

import logging
import time
import urllib.request
from dataclasses import dataclass

from langchain_core.messages import HumanMessage
from langchain_ollama import ChatOllama

from .config import ProviderConfig

log = logging.getLogger("gateway.providers")


class ProviderError(RuntimeError):
    """Raised when a provider fails to produce a usable response."""


class EmptyResponseError(ProviderError):
    """Raised when the model returns an empty response."""


@dataclass
class ProviderResult:
    text: str
    latency: float
    provider: str
    model: str


def _build_llm(cfg: ProviderConfig) -> ChatOllama:
    """Build a ChatOllama, tolerating the timeout kwarg rename across versions."""
    last_error: TypeError | None = None
    for kw in ("request_timeout", "timeout"):
        try:
            return ChatOllama(
                model=cfg.model,
                base_url=cfg.base_url,
                temperature=0,
                **{kw: cfg.timeout},
            )
        except TypeError as exc:  # kwarg not supported in this version
            last_error = exc
    log.debug("falling back to default timeout (%s)", last_error)
    return ChatOllama(model=cfg.model, base_url=cfg.base_url, temperature=0)


class OllamaProvider:
    """Talks to one Ollama model. Implements the provider protocol used by Gateway."""

    def __init__(self, cfg: ProviderConfig):
        self.cfg = cfg
        self._llm = _build_llm(cfg)

    def generate(self, prompt: str) -> ProviderResult:
        started = time.perf_counter()
        try:
            response = self._llm.invoke([HumanMessage(content=prompt)])
        except Exception as exc:
            raise ProviderError(f"{self.cfg.name}: {exc}") from exc

        latency = time.perf_counter() - started
        text = response.content if isinstance(response.content, str) else str(response.content)
        text = text.strip()
        if not text:
            raise EmptyResponseError(f"{self.cfg.name}: model returned an empty response")

        return ProviderResult(
            text=text,
            latency=latency,
            provider=self.cfg.name,
            model=self.cfg.model,
        )

    def healthy(self) -> bool:
        """Cheap liveness probe: GET {base_url}/api/tags."""
        try:
            url = self.cfg.base_url.rstrip("/") + "/api/tags"
            with urllib.request.urlopen(url, timeout=5) as resp:
                return resp.status == 200
        except Exception:
            return False
