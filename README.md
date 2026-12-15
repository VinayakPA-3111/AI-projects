# AI Projects Portfolio

Three production-style, interview-ready AI engineering projects. All run **100% free & local** via [Ollama](https://ollama.com) — no API keys, no cloud bills.

| # | Project | Core Concepts | Maps to |
|---|---------|---------------|---------|
| 1 | [`llm-gateway/`](llm-gateway/) | Fallback routing, circuit breaker, retries, health checks, observability | Coaldev (LLM automation), Barclays (reliability) |
| 2 | [`rag-hybrid/`](rag-hybrid/) | RAG, vector + BM25 hybrid search, Reciprocal Rank Fusion, citations | SAS (RAG pipelines), PwC (data) |
| 3 | [`agent-orchestrator/`](agent-orchestrator/) | Multi-agent planning, tool use, critic/replanning loop | SAS (Agentic AI), Barclays (AI engineering) |

## Quick start (once for all projects)

```powershell
# 1. Install Ollama: https://ollama.com/download  (then start it)

# 2. Pull the models (~3 GB total)
ollama pull llama3.2:3b      # main chat model
ollama pull qwen2.5:3b       # fallback model (project 1)
ollama pull gemma2:2b        # 2nd fallback (project 1)
ollama pull nomic-embed-text # embeddings (project 2)

# 3. Each project has its own venv
cd llm-gateway
python -m venv .venv
.venv\Scripts\activate      # PowerShell (use `source .venv/bin/activate` on macOS/Linux)
pip install -r requirements.txt
python demo.py
```

## Repository layout

```
ai-projects/
├── README.md                ← you are here
├── llm-gateway/             # Project 1: fallback routing gateway
├── rag-hybrid/              # Project 2: RAG + hybrid search
└── agent-orchestrator/      # Project 3: multi-agent system
```

Each project README contains: architecture diagram, setup, usage, and **interview talking points**.
