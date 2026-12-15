"""Deterministic tools available to the agents.

Design rules:
- Every tool validates its inputs and raises ToolError with an actionable message;
  the orchestrator converts tool errors into observations so agents can self-correct.
- No eval(), no shell exec — the calculator uses a whitelisted AST evaluator.
"""

from __future__ import annotations

import ast
import math
import operator
from pathlib import Path

import pandas as pd

DOC_SUFFIXES = {".md", ".txt"}


class ToolError(RuntimeError):
    """Recoverable tool failure with a message an agent can learn from."""


# --------------------------------------------------------------------- calculator
_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_FUNCTIONS = {
    "abs": abs,
    "min": min,
    "max": max,
    "round": round,
    "sqrt": math.sqrt,
    "log": math.log,
    "log10": math.log10,
    "pow": pow,
}


class Calculator:
    name = "calculator"
    description = (
        "Evaluate an arithmetic expression. "
        "Args: {expression: str}. Supports + - * / // % **, parentheses, and "
        "functions abs, min, max, round, sqrt, log, log10, pow. "
        "Example: {'expression': '(241000 + 268000 + 259000) / 3'}"
    )

    def run(self, args: dict) -> str:
        expr = str(args.get("expression", "")).strip()
        if not expr:
            raise ToolError("calculator: 'expression' is required")
        try:
            tree = ast.parse(expr, mode="eval")
        except SyntaxError as exc:
            raise ToolError(f"calculator: invalid expression: {exc.msg}") from exc
        try:
            return str(self._eval(tree.body))
        except ToolError:
            raise
        except ZeroDivisionError:
            raise ToolError("calculator: division by zero") from None
        except Exception as exc:
            raise ToolError(f"calculator: {exc}") from exc

    def _eval(self, node: ast.AST) -> float:
        if (
            isinstance(node, ast.Constant)
            and isinstance(node.value, (int, float))
            and not isinstance(node.value, bool)
        ):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
            return _BIN_OPS[type(node.op)](self._eval(node.left), self._eval(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
            return _UNARY_OPS[type(node.op)](self._eval(node.operand))
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in _FUNCTIONS
        ):
            if node.keywords:
                raise ToolError("calculator: keyword arguments are not allowed")
            return _FUNCTIONS[node.func.id](*[self._eval(a) for a in node.args])
        raise ToolError(
            f"calculator: unsupported element '{type(node).__name__}' — "
            "only numbers, + - * / // % **, parentheses and whitelisted functions"
        )


# ------------------------------------------------------------------------ csv_stats
class CsvStats:
    name = "csv_stats"
    description = (
        "Analyze a CSV file. "
        "Args: {path: str, group_by?: str, metric?: str, top_n?: int}. "
        "With group_by + metric: sums metric per group, sorted descending. "
        "Without: shows columns, sample rows and numeric summary. "
        "Example: {'path': 'data/sales.csv', 'group_by': 'region', 'metric': 'revenue', 'top_n': 3}"
    )

    def run(self, args: dict) -> str:
        path = Path(str(args.get("path", "")).strip())
        if not str(args.get("path", "")).strip():
            raise ToolError("csv_stats: 'path' is required")
        if not path.exists():
            raise ToolError(f"csv_stats: file not found: {path}")
        if path.suffix.lower() != ".csv":
            raise ToolError(f"csv_stats: only .csv files are supported (got {path.suffix})")
        try:
            df = pd.read_csv(path)
        except Exception as exc:
            raise ToolError(f"csv_stats: cannot read CSV: {exc}") from exc
        if df.empty:
            return f"{path.name} has no data rows."

        group_by = args.get("group_by") or None
        metric = args.get("metric") or None
        top_n = int(args.get("top_n", 10))

        if group_by and metric:
            for col in (group_by, metric):
                if col not in df.columns:
                    raise ToolError(
                        f"csv_stats: no column '{col}'. Available columns: {list(df.columns)}"
                    )
            if not pd.api.types.is_numeric_dtype(df[metric]):
                raise ToolError(
                    f"csv_stats: metric '{metric}' is not numeric "
                    f"(dtype={df[metric].dtype})"
                )
            table = (
                df.groupby(group_by)[metric]
                .agg(total="sum", average="mean", rows="count")
                .sort_values("total", ascending=False)
                .head(top_n)
            )
            n_groups = df[group_by].nunique()
            return (
                f"Top {len(table)} of {n_groups} '{group_by}' groups by total {metric}:\n"
                + table.round(2).to_string()
            )

        lines = [
            f"File: {path.name}",
            f"Columns: {list(df.columns)}",
            f"Rows: {len(df)}",
            "",
            df.head(min(top_n, 10)).to_string(index=False),
        ]
        numeric = df.select_dtypes(include="number")
        if not numeric.empty:
            lines += ["", "Numeric summary:", numeric.describe().round(2).to_string()]
        return "\n".join(lines)


# ---------------------------------------------------------------------- text_search
class TextSearch:
    name = "text_search"
    description = (
        "Case-insensitive keyword search over .md/.txt files in a directory. "
        "Args: {query: str, dir?: str, max_results?: int}. "
        "Returns 'file:line: text' matches. "
        "Example: {'query': 'reciprocal rank fusion', 'dir': 'data/notes'}"
    )

    def run(self, args: dict) -> str:
        query = str(args.get("query", "")).strip().lower()
        if not query:
            raise ToolError("text_search: 'query' is required")
        root = Path(str(args.get("dir", "data")))
        if not root.exists():
            raise ToolError(f"text_search: directory not found: {root}")
        max_results = int(args.get("max_results", 8))

        hits: list[str] = []
        for file in sorted(root.rglob("*")):
            if not file.is_file() or file.suffix.lower() not in DOC_SUFFIXES:
                continue
            text = file.read_text(encoding="utf-8", errors="ignore")
            for line_no, line in enumerate(text.splitlines(), 1):
                if query in line.lower():
                    hits.append(f"{file.as_posix()}:{line_no}: {line.strip()[:160]}")
                    if len(hits) >= max_results:
                        return "\n".join(hits)
        return "\n".join(hits) if hits else f"No matches for '{query}' in {root}"


# ---------------------------------------------------------------------- file_reader
class FileReader:
    name = "file_reader"
    description = (
        "Read a text file (.md/.txt/.csv). "
        "Args: {path: str, max_lines?: int}. Returns the first max_lines lines (default 60). "
        "Example: {'path': 'data/sales.csv', 'max_lines': 20}"
    )

    def run(self, args: dict) -> str:
        raw = str(args.get("path", "")).strip()
        if not raw:
            raise ToolError("file_reader: 'path' is required")
        path = Path(raw)
        if not path.exists():
            raise ToolError(f"file_reader: file not found: {path}")
        max_lines = int(args.get("max_lines", 60))
        lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
        body = "\n".join(lines[:max_lines])
        if len(lines) > max_lines:
            body += f"\n... ({len(lines) - max_lines} more lines truncated)"
        return body or "(empty file)"


# ------------------------------------------------------------------------- registry
class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, object] = {}

    def register(self, tool) -> None:
        self._tools[tool.name] = tool

    def get(self, name: str):
        return self._tools.get(name)

    def __contains__(self, name: str) -> bool:
        return name in self._tools

    def run(self, name: str, args: dict) -> str:
        tool = self._tools.get(name)
        if tool is None:
            raise ToolError(
                f"unknown tool '{name}'. Available: {sorted(self._tools)}"
            )
        return str(tool.run(args or {}))

    def schema_text(self) -> str:
        return "\n".join(
            f"- {tool.name}: {tool.description}" for tool in self._tools.values()
        )


def default_tools() -> ToolRegistry:
    registry = ToolRegistry()
    for tool in (Calculator(), CsvStats(), TextSearch(), FileReader()):
        registry.register(tool)
    return registry
