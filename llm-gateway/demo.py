"""Demo: health check, normal routing, and live failover.

Usage:
    python demo.py                       # normal request (routes to priority 1)
    python demo.py --simulate-failure    # prepend a broken provider to watch fallback
    python demo.py --prompt "your question"
"""

from __future__ import annotations

import argparse
import logging

from gateway import Gateway, ProviderConfig, OllamaProvider

DEFAULT_PROMPT = (
    "In exactly two sentences, explain what a circuit breaker "
    "does in a microservices architecture."
)


def print_health(gw: Gateway) -> None:
    print("\nHEALTH CHECK")
    for name, ok in gw.health_check().items():
        mark = "[OK]  " if ok else "[DOWN]"
        print(f"  {mark} {name}")


def main() -> None:
    parser = argparse.ArgumentParser(description="LLM Gateway demo")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument(
        "--simulate-failure",
        action="store_true",
        help="insert a broken provider first so you can watch fallback happen",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)-7s %(name)s: %(message)s",
    )

    gw = Gateway()

    if args.simulate_failure:
        ghost = OllamaProvider(
            ProviderConfig(
                name="ghost-model",
                model="does-not-exist:latest",
                priority=0,
                timeout=5,
                max_retries=0,
            )
        )
        gw.providers.insert(0, ghost)
        print("\n>>> Simulating failure: a broken provider was placed at priority 0")

    print_health(gw)

    print(f"\nPROMPT: {args.prompt}")
    try:
        resp = gw.generate(args.prompt)
    except Exception as exc:
        print(f"\nFAILED: {exc}")
        return

    print(f"\nRESPONSE (via {resp.provider} / {resp.model}, {resp.latency:.2f}s)")
    print("-" * 60)
    print(resp.text)
    print("-" * 60)

    print("ATTEMPTS:")
    for a in resp.attempts:
        mark = "OK " if a.ok else "FAIL"
        print(f"  [{mark}] {a.provider:<12} {a.error or f'{a.latency:.2f}s'}")

    print("\nSTATS")
    print(gw.stats_summary())


if __name__ == "__main__":
    main()
