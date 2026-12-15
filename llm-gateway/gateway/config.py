"""Configuration models and YAML loading for the gateway."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

DEFAULT_CONFIG = Path(__file__).parent / "config.yaml"


@dataclass
class ProviderConfig:
    name: str
    model: str
    base_url: str = "http://localhost:11434"
    priority: int = 100
    timeout: float = 30.0
    max_retries: int = 1
    enabled: bool = True


@dataclass
class CircuitBreakerConfig:
    failure_threshold: int = 3
    cooldown_seconds: float = 60.0


@dataclass
class RetryConfig:
    backoff_base: float = 1.0
    max_backoff: float = 8.0


@dataclass
class GatewayConfig:
    providers: list[ProviderConfig]
    breaker: CircuitBreakerConfig
    retry: RetryConfig


def load_config(path: str | Path = DEFAULT_CONFIG) -> GatewayConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}

    providers = [
        ProviderConfig(**p) for p in raw.get("providers", [])
    ]
    providers.sort(key=lambda p: p.priority)

    breaker = CircuitBreakerConfig(**raw.get("circuit_breaker", {}))
    retry = RetryConfig(**raw.get("retry", {}))

    if not providers:
        raise ValueError(f"No providers configured in {path}")

    return GatewayConfig(providers=providers, breaker=breaker, retry=retry)
