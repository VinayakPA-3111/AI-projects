"""Demo: run tasks through the multi-agent orchestration pipeline.

Usage:
    python demo.py                                  # both demo tasks
    python demo.py --task csv                       # CSV analysis task
    python demo.py --task notes                     # research task
    python demo.py --task custom --question "..."   # your own task
"""

from __future__ import annotations

import argparse
import logging
import time

from orchestrator import Orchestrator

DEMO_TASKS = {
    "csv": (
        "Using data/sales.csv, which region had the highest total revenue? "
        "Report the top 3 regions with their total revenue, then give a "
        "one-line business insight."
    ),
    "notes": (
        "Search data/notes for guidance on hybrid search, then summarize the "
        "3 best practices as a short checklist, citing the source file names."
    ),
}


def run_task(task: str, model: str, max_rounds: int) -> None:
    print(f"\n{'=' * 72}\nTASK: {task}\n{'=' * 72}")
    started = time.time()
    orchestrator = Orchestrator(model=model, max_rounds=max_rounds)
    result = orchestrator.run(task)

    print("\nTRACE")
    for line in result.trace:
        print(f"  {line}")

    print(
        f"\nFINAL ANSWER  (score {result.score}/10, "
        f"{result.rounds} round(s), {time.time() - started:.0f}s)"
    )
    print("-" * 72)
    print(result.final_answer)
    print("-" * 72)


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-agent orchestrator demo")
    parser.add_argument("--task", choices=[*DEMO_TASKS, "custom"], default="all")
    parser.add_argument("--question", help="task text when --task custom")
    parser.add_argument("--model", default="llama3.2:3b")
    parser.add_argument("--max-rounds", type=int, default=2)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    if args.task == "custom":
        if not args.question:
            parser.error("--task custom requires --question")
        run_task(args.question, args.model, args.max_rounds)
    elif args.task == "all":
        for task in DEMO_TASKS.values():
            run_task(task, args.model, args.max_rounds)
    else:
        run_task(DEMO_TASKS[args.task], args.model, args.max_rounds)


if __name__ == "__main__":
    main()
