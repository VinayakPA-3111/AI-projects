# Project 3 — Agent Orchestration System

A multi-agent pipeline where a **planner** decomposes a task into steps, routes each step to a **specialized worker agent** (with real tools), and a **critic** scores the result — triggering a **replan loop** until quality passes or rounds run out. Full trace of every decision is printed.

## Architecture

```
                          ┌──────────────────────────────────────────────┐
        task ───────────► │              ORCHESTRATOR                    │
                          │                                              │
                          │   ┌──────────┐   JSON plan (1-4 steps)       │
                          │   │ PLANNER  │──────────────┐                │
                          │   └──────────┘              ▼                │
                          │                    step: agent + tool + args │
                          │        ┌──────────────┬──────────────┐       │
                          │        ▼              ▼              ▼       │
                          │   ┌──────────┐  ┌───────────┐  ┌──────────┐  │
                          │   │ ANALYST  │  │RESEARCHER │  │ WRITER   │  │
                          │   │ csv_stats│  │text_search│  │synthesize│  │
                          │   └────┬─────┘  └─────┬─────┘  └────┬─────┘  │
                          │        └───────► step outputs ◄─────┘       │
                          │                        │                    │
                          │                        ▼                    │
                          │                 ┌────────────┐              │
                          │                 │   CRITIC   │ score 0-10   │
                          │                 └─────┬──────┘              │
                          │            score ≥ 8 ─┤─ else: feedback ──► │
                          │               ▼       │   back to PLANNER   │
                          │          FINAL ANSWER (max_rounds = 2)      │
                          └──────────────────────────────────────────────┘
```

## Tools (deterministic, safe)

| Tool | Purpose | Safety |
|---|---|---|
| `calculator` | arithmetic expressions | AST whitelist — only math nodes/functions allowed, **no `eval()`** |
| `csv_stats` | group-by/sum/describe on CSV | column + dtype validation, errors become observations |
| `text_search` | keyword search over `.md/.txt` | read-only, capped results |
| `file_reader` | read a file (line-capped) | path existence check, truncation |

Agents **never fabricate data**: the planner must call a tool to get real numbers, and tool errors are fed back as observations instead of crashing the run.

## Setup

```powershell
ollama pull llama3.2:3b
pip install -r requirements.txt
```

## Usage

```powershell
python demo.py                    # runs both demo tasks (CSV analysis + notes research)
python demo.py --task csv         # "Which region had the highest total revenue?"
python demo.py --task notes       # "Summarize hybrid-search best practices, cite files"
python demo.py --task custom --question "your own task"
python demo.py --max-rounds 3     # allow more critic-driven replans
```

Sample output:

```
TRACE:
  [round 1] step:analyst tool=csv_stats args={'path': 'data/sales.csv', 'group_by': 'region', ...}
  [round 1] analyst -> South has the highest total revenue at 668000...
  [round 1] critic score=9/10 feedback=Accurate, all three regions correct.
FINAL ANSWER (score 9/10, 1 round(s), 41s)
```

## Project layout

```
agent-orchestrator/
├── orchestrator/
│   ├── llm.py         # Ollama ChatOllama factory (version-tolerant)
│   ├── tools.py       # 4 safe tools + ToolRegistry
│   ├── agents.py      # Agent class + planner/worker/critic prompts + JSON extraction
│   └── pipeline.py    # Orchestrator: plan → execute → critique → replan
├── data/
│   ├── sales.csv      # demo dataset
│   └── notes/         # demo knowledge notes
├── demo.py
└── requirements.txt
```

## Interview talking points

- **Why planner/executor/critic separation?** Single "do everything" agents drift and can't self-correct. Separation of concerns gives (a) structured JSON plans you can log/test, (b) specialized prompts per role, (c) an independent quality gate.
- **Replanning loop:** critic feedback is injected into the next planning call — this is the core loop behind Reflexion-style agents. Bounded by `max_rounds` to cap latency/cost.
- **JSON-only outputs + robust extraction** (strip fences, slice braces) — LLMs wrap JSON in prose; parsing must be defensive.
- **Tool errors as observations:** failure is information — the agent sees "column not found: Regions (columns: [...])" and corrects itself instead of hallucinating.
- **Safety:** no `eval()`, no shell exec — an AST-whitelisted calculator. For real code-execution agents you'd add sandboxing (containers, WASM, network isolation).
- **Extensions:** streaming steps to a UI, LangGraph for DAG-shaped plans (parallel steps), persistent memory across runs, token/latency budget per run, human-in-the-loop approval gates.
