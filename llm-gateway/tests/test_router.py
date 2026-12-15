"""Unit tests for the gateway — use fake providers, no Ollama required.

Run:  python -m unittest discover -s tests -v
"""

from __future__ import annotations

import unittest

from gateway import AllProvidersFailed, Gateway, GatewayConfig, ProviderConfig
from gateway.config import CircuitBreakerConfig, RetryConfig
from gateway.providers import ProviderResult


class FakeProvider:
    """Stands in for OllamaProvider; fails `fail_times` times, then succeeds."""

    def __init__(self, name: str, fail_times: int = 0, priority: int = 1):
        self.cfg = ProviderConfig(
            name=name, model="fake", priority=priority, max_retries=0, timeout=1
        )
        self.fail_times = fail_times
        self.calls = 0

    def generate(self, prompt: str) -> ProviderResult:
        self.calls += 1
        if self.fail_times > 0:
            self.fail_times -= 1
            raise RuntimeError(f"{self.cfg.name} unavailable")
        return ProviderResult(
            text=f"answer from {self.cfg.name}",
            latency=0.01,
            provider=self.cfg.name,
            model="fake",
        )

    def healthy(self) -> bool:
        return self.fail_times == 0


def make_gateway(providers, threshold: int = 3) -> Gateway:
    cfg = GatewayConfig(
        providers=[p.cfg for p in providers],
        breaker=CircuitBreakerConfig(failure_threshold=threshold, cooldown_seconds=60),
        retry=RetryConfig(backoff_base=0.0, max_backoff=0.0),  # no sleeping in tests
    )
    return Gateway(config=cfg, providers=providers)


class GatewayTests(unittest.TestCase):
    def test_routes_to_highest_priority(self):
        p1 = FakeProvider("primary", priority=1)
        p2 = FakeProvider("secondary", priority=2)
        resp = make_gateway([p1, p2]).generate("hi")
        self.assertEqual(resp.provider, "primary")
        self.assertEqual(len(resp.attempts), 1)
        self.assertTrue(resp.attempts[0].ok)

    def test_falls_back_when_primary_fails(self):
        p1 = FakeProvider("primary", fail_times=99, priority=1)
        p2 = FakeProvider("secondary", priority=2)
        resp = make_gateway([p1, p2]).generate("hi")
        self.assertEqual(resp.provider, "secondary")
        self.assertFalse(resp.attempts[0].ok)
        self.assertTrue(resp.attempts[1].ok)

    def test_raises_when_all_fail(self):
        p1 = FakeProvider("primary", fail_times=99)
        p2 = FakeProvider("secondary", fail_times=99)
        with self.assertRaises(AllProvidersFailed):
            make_gateway([p1, p2]).generate("hi")

    def test_circuit_breaker_skips_dead_provider(self):
        p1 = FakeProvider("primary", fail_times=99, priority=1)
        p2 = FakeProvider("secondary", priority=2)
        gw = make_gateway([p1, p2], threshold=2)

        gw.generate("1")  # primary failure #1
        gw.generate("2")  # primary failure #2 -> breaker opens
        calls_before = p1.calls

        gw.generate("3")  # primary must be skipped now
        self.assertEqual(p1.calls, calls_before, "open circuit should skip provider")
        # ...but traffic still flows via fallback
        self.assertEqual(gw.generate("4").provider, "secondary")

    def test_stats_recorded(self):
        gw = make_gateway([FakeProvider("primary")])
        gw.generate("hi")
        self.assertIn("ok=1", gw.stats_summary())


if __name__ == "__main__":
    unittest.main()
