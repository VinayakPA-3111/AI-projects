# Ollama Setup and Operations

Ollama runs large language models locally on your own machine with a simple
REST API on `http://localhost:11434`. It handles model weights, GPU/CPU
scheduling, and request batching for you.

## Installation

Download the installer from ollama.com/download for Windows, macOS, or Linux.
After installation the Ollama service starts automatically and exposes:

- `GET /api/tags` — list installed models (commonly used as a health check)
- `POST /api/generate` — single-shot completion
- `POST /api/chat` — multi-turn chat
- `POST /api/embeddings` — text embeddings for retrieval pipelines

## Pulling models

    ollama pull llama3.2:3b        # ~2 GB, good general chat model
    ollama pull qwen2.5:3b         # ~1.9 GB, strong multilingual + code
    ollama pull gemma2:2b          # ~1.6 GB, fast lightweight fallback
    ollama pull nomic-embed-text   # ~270 MB, embeddings for RAG

Tags like `:3b` select the parameter count: smaller models are faster and
use less memory but are less capable. A 3B model typically needs about
4 GB of RAM or VRAM with quantization.

## Verifying a model works

    ollama run llama3.2:3b "say ok"

If the CLI answers, the same model can be called from Python through the
`langchain-ollama` package's `ChatOllama` class or the raw REST API.

## Operational tips for gateways

- Keep a **health check** endpoint (`/api/tags`) separate from generation:
  it is cheap and does not load a model into memory.
- Set **request timeouts** explicitly; a stuck model load can otherwise hang
  a caller indefinitely.
- Run **at least two models** so a gateway can fall back when one model is
  being updated (`ollama pull` can briefly make a tag unavailable).
- Watch memory: each loaded model occupies RAM until Ollama unloads it after
  five minutes of inactivity by default (tunable via OLLAMA_KEEP_ALIVE).
