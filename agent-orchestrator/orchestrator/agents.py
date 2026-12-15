"""Agents: base class + system prompts for planner, workers, and critic.

All agents share one LLM instance (cost/latency) but have distinct roles.
Planner and critic must answer in JSON; extraction is defensive (fences, prose).
"""

from __future__ import annotations

import json
import re

from langchain_core.messages import HumanMessage, SystemMessage

from .llm import get_llm


def extract_json(text: str) -> dict:
    """Pull the first JSON object out of an LLM reply (tolerates ``` fences/prose)."""
    cleaned = re.sub(r"```(?:json)?|```", "", text).strip()
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start == -1 or end <= start:
        raise ValueError(f"no JSON object found in: {text[:200]!r}")
    data = json.loads(cleaned[start : end + 1])
    if not isinstance(data, dict):
        raise ValueError("JSON is not an object")
    return data


class Agent:
    def __init__(self, name: str, system_prompt: str, llm=None):
        self.name = name
        self.system = system_prompt
        self.llm = llm or get_llm()

    def run(self, prompt: str) -> str:
        response = self.llm.invoke(
            [SystemMessage(content=self.system), HumanMessage(content=prompt)]
        )
        content = response.content if isinstance(response.content, str) else str(response.content)
        return content.strip()


# --------------------------------------------------------------------------- prompts
PLANNER_SYSTEM = """You are the PLANNER in a multi-agent system.
Decompose the task into 1-4 sequential steps and assign each to a worker.

Workers: analyst (numbers/CSV), researcher (documents/notes), writer (final prose).
Output ONLY JSON, no fences, no commentary:
{"steps": [{"agent": "analyst|researcher|writer",
            "instruction": "<what this step must accomplish>",
            "tool": "<tool name or null>",
            "args": {...}}]}

Rules:
- tool must be EXACTLY one from the provided tool list, or null.
- Use a tool whenever the answer needs real data (files, numbers). NEVER guess
  file contents or invent numbers — the tool output is the only source of truth.
- Pass the correct file path in args (the task usually names it).
- If a previous attempt failed, fix the plan using the critic feedback."""

CRITIC_SYSTEM = """You are the CRITIC. Judge the result against the task strictly.
Score from 0-10:
- 9-10: fully correct, complete, all numbers/claims supported by tool output.
- 6-8: mostly right, minor gaps.
- 0-5: wrong numbers, missing parts, or unsupported claims.
Output ONLY JSON, no fences:
{"score": <0-10 integer>, "feedback": "<specific, actionable fix if score < 9>"}
If the score is below 9, say exactly what to change."""

ANALYST_SYSTEM = """You are the ANALYST worker agent.
Use ONLY the tool output provided. Never invent, estimate, or "recall" numbers
that are not literally in the tool output. If the tool output is missing or
errored, say exactly what is missing instead of guessing. Be precise and terse."""

RESEARCHER_SYSTEM = """You are the RESEARCHER worker agent.
Answer using ONLY the provided notes/tool output. Quote or cite the source file
names. If the notes do not contain the answer, say so explicitly."""

WRITER_SYSTEM = """You are the WRITER worker agent.
Two duties depending on the prompt:
1. Step mode: produce the concise result of your assigned step from the given
   tool output.
2. Synthesis mode: combine all step results into a clear final answer for the
   user — structured, max ~150 words, facts only from the step results."""
