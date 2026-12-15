# Project 1 — LLM Gateway with Fallback Routing

A resilient gateway in front of multiple local LLMs. One endpoint for your app; the gateway handles **priority routing, retries with exponential backoff, circuit breaking, and health checks** — if the primary model fails, times out, or returns empty, traffic falls back to the next model automatically.

## Architecture

```
                 ┌────────────────────────────────────────────────┐
   app  ──────►  │              LLM  GATEWAY                      │
   prompt        │                                                │
                 │  1. health / circuit-breaker check             │
                 │  2. route by priority ──► retry w/ backoff     │
                 │  3. record latency, failures, stats            │
                 └───────┬───────────────┬───────────────┬────────┘
                         ▼               ▼               ▼
                  ┌────────────┐  ┌────────────┐  ┌────────────┐
                  │ llama3.2   │  │  qwen2.5   │  │  gemma2    │   (priority 1→2→3)
                  │  (primary) │  │ (fallback) │  │ (last resort)
                  └─────┬──────┘  └─────┬──────┘  └─────┬──────┘
                        └─────────── Ollama (localhost:11434) ──────┘
```

## Fallback flow

```
request ─► provider[1] ──fail/timeout──► provider[2] ──fail──► provider[3] ──fail──► AllProvidersFailed
              │ ok                            │ ok
              ▼                               ▼
          respond                        respond
```

- **Retries:** each provider retries `max_retries` times with exponential backoff (`1s, 2s, 4s…` capped)
- **Circuit breaker:** after `failure_threshold` consecutive failures a provider is skipped for `cooldown_seconds` (then half-open — one probe request allowed)
- **Observability:** every attempt (success/failure/latency) is logged and aggregated in `stats()`

## Setup

```powershell
ollama pull llama3.2:3b
ollama pull qwen2.5:3b
ollama pull gemma2:2b

pip install -r requirements.txt
```

## Usage

```powershell
python demo.py                              # health check + normal request (routes to priority 1)
python demo.py --simulate-failure           # injects a broken provider → watch live fallback
python demo.py --prompt "Explain RRF in 2 lines"
```

Example output:

```
HEALTH CHECK
  [OK]   llama3.2   (llama3.2:3b)
  [OK]   qwen2.5    (qwen2.5:3b)
  [OK]   gemma2     (gemma2:2b)

WARNING gateway.router: ghost-model failed (try 1/1): ...
INFO gateway.router: llama3.2 responded in 0.84s
RESPONSE (via llama3.2 / llama3.2:3b, 0.84s)
  ...
ATTEMPTS: ghost-model=FAIL | llama3.2=OK
```

## Programmatic use

```python
from gateway import Gateway

gw = Gateway()                      # loads gateway/config.yaml
resp = gw.generate("Summarize ITSM in one sentence")
print(resp.text, resp.provider, resp.latency)
gw.health_check()                   # {'llama3.2': True, ...}
print(gw.stats_summary())           # per-provider ok/fail/avg latency
```

## Tests (no Ollama required)

```powershell
python -m unittest discover -s tests -v
```

Uses fake providers to verify: priority ordering, fallback after failure, circuit-breaker opening, and retry behavior.

## Interview talking points

- **Why a gateway?** Apps shouldn't hardcode one model — the gateway gives a single stable endpoint, vendor/model swappability, and graceful degradation.
- **Fallback vs retry:** retries handle transient errors *within* a provider; fallback handles *provider-level* failure. We do both, layered.
- **Circuit breaker** prevents hammering a dead model (avoids 30s timeouts on every request) — closed → open → half-open states.
- **Exponential backoff** reduces load on a recovering service; capped so latency stays predictable.
- **Extensions:** token-based load balancing across replicas, cost/latency-aware routing, streaming pass-through, OpenAI-compatible `/v1/chat/completions` facade, Prometheus metrics.
