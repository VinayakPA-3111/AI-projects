"""Core routing logic: priority order, retries, backoff, circuit breaker, stats."""

from __future__ import annotations

import logging
import time
from collections import defaultdict
from dataclasses import dataclass, field

from .config import GatewayConfig, load_config
from .providers import OllamaProvider

log = logging.getLogger("gateway.router")


@dataclass
class Attempt:
    provider: str
    ok: bool
    error: str = ""
    latency: float = 0.0


@dataclass
class GatewayResponse:
    text: str
    provider: str
    model: str
    latency: float
    attempts: list[Attempt] = field(default_factory=list)


class AllProvidersFailed(RuntimeError):
    """Every provider (and its retries) failed."""

    def __init__(self, attempts: list[Attempt]):
        self.attempts = attempts
        detail = "; ".join(f"{a.provider}={a.error or 'ok'}" for a in attempts)
        super().__init__(f"All providers failed -> {detail}")


class CircuitBreaker:
    """Per-provider breaker: closed -> open -> half-open.

    open:    skip provider until cooldown expires
    half-open: after cooldown, allow one probe; success closes, failure re-opens
    """

    def __init__(self, failure_threshold: int = 3, cooldown_seconds: float = 60.0):
        self.threshold = failure_threshold
        self.cooldown = cooldown_seconds
        self._failures: dict[str, int] = defaultdict(int)
        self._open_until: dict[str, float] = {}

    def allow(self, name: str) -> bool:
        until = self._open_until.get(name, 0.0)
        if time.time() < until:
            return False
        if until:  # cooldown expired -> half-open probe
            self._failures[name] = 0
            self._open_until.pop(name, None)
            log.info("circuit half-open for %s (probe allowed)", name)
        return True

    def record_success(self, name: str) -> None:
        self._failures[name] = 0
        self._open_until.pop(name, None)

    def record_failure(self, name: str) -> None:
        self._failures[name] += 1
        if self._failures[name] >= self.threshold:
            self._open_until[name] = time.time() + self.cooldown
            log.warning(
                "circuit OPEN for %s after %d failures — skipping for %.0fs",
                name, self._failures[name], self.cooldown,
            )


class Gateway:
    """Single entry point that fans out to providers by priority with graceful degradation.

    Providers can be injected (for tests) or built from config.
    """

    def __init__(
        self,
        config: GatewayConfig | None = None,
        providers: list | None = None,
    ):
        self.config = config or load_config()
        self.providers = (
            providers
            if providers is not None
            else [OllamaProvider(p) for p in self.config.providers if p.enabled]
        )
        self.breaker = CircuitBreaker(
            failure_threshold=self.config.breaker.failure_threshold,
            cooldown_seconds=self.config.breaker.cooldown_seconds,
        )
        self._stats: dict[str, dict] = {}

    # ------------------------------------------------------------------ routing
    def generate(self, prompt: str) -> GatewayResponse:
        attempts: list[Attempt] = []

        for provider in self.providers:
            cfg = provider.cfg

            if not self.breaker.allow(cfg.name):
                attempts.append(Attempt(cfg.name, False, "circuit breaker open"))
                log.warning("%s skipped (circuit open)", cfg.name)
                continue

            max_tries = cfg.max_retries + 1
            for attempt_no in range(max_tries):
                try:
                    result = provider.generate(prompt)
                except Exception as exc:
                    self.breaker.record_failure(cfg.name)
                    attempts.append(Attempt(cfg.name, False, str(exc)))
                    log.warning(
                        "%s failed (try %d/%d): %s",
                        cfg.name, attempt_no + 1, max_tries, exc,
                    )
                    if attempt_no < max_tries - 1:
                        delay = min(
                            self.config.retry.backoff_base * (2 ** attempt_no),
                            self.config.retry.max_backoff,
                        )
                        log.info("backing off %.1fs before retry", delay)
                        time.sleep(delay)
                    continue  # next retry, or fall through to next provider

                # success
                self.breaker.record_success(cfg.name)
                attempts.append(Attempt(cfg.name, True, "", result.latency))
                stats = self._stats.setdefault(
                    cfg.name, {"ok": 0, "fail": 0, "latency": []}
                )
                stats["ok"] += 1
                stats["latency"].append(result.latency)
                log.info(
                    "%s responded in %.2fs (attempt %d)",
                    cfg.name, result.latency, attempt_no + 1,
                )
                return GatewayResponse(
                    text=result.text,
                    provider=cfg.name,
                    model=cfg.model,
                    latency=result.latency,
                    attempts=attempts,
                )

            stats = self._stats.setdefault(cfg.name, {"ok": 0, "fail": 0, "latency": []})
            stats["fail"] += 1

        raise AllProvidersFailed(attempts)

    # ------------------------------------------------------------ observability
    def health_check(self) -> dict[str, bool]:
        return {p.cfg.name: p.healthy() for p in self.providers}

    def stats_summary(self) -> str:
        if not self._stats:
            return "no traffic yet"
        lines = []
        for name, s in self._stats.items():
            avg = sum(s["latency"]) / len(s["latency"]) if s["latency"] else 0.0
            lines.append(
                f"  {name:<12} ok={s['ok']:<3} fail={s['fail']:<3} avg_latency={avg:.2f}s"
            )
        return "\n".join(lines)
