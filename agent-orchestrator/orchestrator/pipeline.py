"""Orchestrator: plan -> execute steps -> synthesize -> critique -> replan."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

from .agents import (
    ANALYST_SYSTEM,
    CRITIC_SYSTEM,
    PLANNER_SYSTEM,
    RESEARCHER_SYSTEM,
    WRITER_SYSTEM,
    Agent,
    extract_json,
)
from .llm import get_llm
from .tools import ToolRegistry, default_tools

log = logging.getLogger("orchestrator.pipeline")


@dataclass
class StepOutput:
    agent: str
    instruction: str
    tool: str | None
    observation: str
    output: str


@dataclass
class RunResult:
    final_answer: str
    score: int
    rounds: int
    trace: list[str] = field(default_factory=list)


class Orchestrator:
    def __init__(
        self,
        model: str = "llama3.2:3b",
        tools: ToolRegistry | None = None,
        max_rounds: int = 2,
        min_score: int = 8,
    ):
        llm = get_llm(model=model)
        self.planner = Agent("planner", PLANNER_SYSTEM, llm)
        self.workers = {
            "analyst": Agent("analyst", ANALYST_SYSTEM, llm),
            "researcher": Agent("researcher", RESEARCHER_SYSTEM, llm),
            "writer": Agent("writer", WRITER_SYSTEM, llm),
        }
        self.critic = Agent("critic", CRITIC_SYSTEM, llm)
        self.tools = tools or default_tools()
        self.max_rounds = max_rounds
        self.min_score = min_score

    # ------------------------------------------------------------------ planning
    def _plan(self, task: str, feedback: str | None, previous: str | None) -> list[dict]:
        parts = [
            f"TASK:\n{task}",
            f"AVAILABLE TOOLS:\n{self.tools.schema_text()}",
        ]
        if previous is not None:
            parts.append(f"PREVIOUS ATTEMPT:\n{previous}")
            parts.append(f"CRITIC FEEDBACK:\n{feedback or '(none)'}")
        parts.append("Output only the JSON plan.")

        plan = extract_json(self.planner.run("\n\n".join(parts)))
        steps = plan.get("steps")
        if not isinstance(steps, list) or not steps:
            raise ValueError(f"planner returned no steps: {plan}")
        return steps

    # ----------------------------------------------------------------- execution
    def _execute_step(self, task: str, step: dict) -> StepOutput:
        agent_name = str(step.get("agent", "writer")).lower()
        worker = self.workers.get(agent_name, self.workers["writer"])
        instruction = str(step.get("instruction", "")).strip()
        tool_name = step.get("tool") or None
        args = step.get("args") or {}

        observation = ""
        if tool_name:
            try:
                observation = self.tools.run(str(tool_name), args)
            except Exception as exc:  # tool errors become observations, not crashes
                observation = f"TOOL ERROR: {exc}"
                log.warning("tool %s failed: %s", tool_name, exc)

        prompt = (
            f"Overall task: {task}\n"
            f"Step instruction: {instruction}\n"
            f"Tool output:\n{observation or '(no tool used)'}\n\n"
            "Produce this step's result now."
        )
        output = worker.run(prompt)
        return StepOutput(agent_name, instruction, str(tool_name) if tool_name else None,
                          observation, output)

    def _synthesize(self, task: str, outputs: list[StepOutput]) -> str:
        blocks = "\n\n".join(
            f"### step {i + 1} — {o.agent} (tool: {o.tool or 'none'})\n"
            f"instruction: {o.instruction}\nresult: {o.output}"
            for i, o in enumerate(outputs)
        )
        return self.workers["writer"].run(
            f"Overall task: {task}\n\nStep results:\n{blocks}\n\n"
            "SYNTHESIS MODE: write the final answer for the user. "
            "Concise, structured, facts only from the step results."
        )

    def _critique(self, task: str, result: str) -> dict:
        try:
            raw = self.critic.run(
                f"TASK:\n{task}\n\nRESULT:\n{result}\n\nOutput only the JSON."
            )
            data = extract_json(raw)
            return {
                "score": max(0, min(10, int(data.get("score", 0)))),
                "feedback": str(data.get("feedback", "")),
            }
        except Exception as exc:
            log.warning("critic failed to produce JSON: %s", exc)
            return {"score": 0, "feedback": f"critic error: {exc}"}

    # --------------------------------------------------------------------- main
    def run(self, task: str) -> RunResult:
        trace: list[str] = []
        feedback: str | None = None
        previous: str | None = None
        score, draft = 0, ""

        for rnd in range(1, self.max_rounds + 1):
            started = time.time()
            steps = self._plan(task, feedback, previous)
            trace.append(f"[round {rnd}] plan: {len(steps)} step(s)")

            outputs: list[StepOutput] = []
            for step in steps:
                out = self._execute_step(task, step)
                outputs.append(out)
                arg_preview = f" args={step.get('args')}" if out.tool else ""
                trace.append(
                    f"[round {rnd}] {out.agent} tool={out.tool or '-'}{arg_preview}"
                )
                trace.append(
                    f"[round {rnd}]   -> {out.output[:180].replace(chr(10), ' ')}"
                )

            draft = self._synthesize(task, outputs)
            critique = self._critique(task, draft)
            score = critique["score"]
            trace.append(
                f"[round {rnd}] critic score={score}/10 "
                f"feedback={critique['feedback'][:200]}"
            )
            trace.append(f"[round {rnd}] elapsed={time.time() - started:.0f}s")

            previous, feedback = draft, critique["feedback"]
            if score >= self.min_score:
                return RunResult(final_answer=draft, score=score, rounds=rnd, trace=trace)

        return RunResult(final_answer=draft, score=score, rounds=self.max_rounds, trace=trace)
