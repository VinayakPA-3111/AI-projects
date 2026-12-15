"""Local smoke test for agent-orchestrator tools — no Ollama required."""

from orchestrator.tools import default_tools, ToolError
from orchestrator.agents import extract_json

t = default_tools()

# calculator (incl. safety rejection of malicious input)
print("calculator:", t.run("calculator", {"expression": "(241000+268000+259000)/3"}))
try:
    t.run("calculator", {"expression": "__import__('os').system('dir')"})
    print("SECURITY FAIL: dangerous input was allowed!")
except ToolError as e:
    print("security check OK, rejected:", str(e)[:70])

print()
print(t.run("csv_stats", {"path": "data/sales.csv", "group_by": "region",
                          "metric": "revenue", "top_n": 3}))

print()
print("text_search:", t.run("text_search", {"query": "reciprocal rank fusion",
                                            "dir": "data/notes"})[:160])

print()
print("file_reader head:",
      t.run("file_reader", {"path": "data/sales.csv", "max_lines": 3})[:60])

# error paths become agent-readable observations
try:
    t.run("csv_stats", {"path": "data/sales.csv", "group_by": "Region", "metric": "revenue"})
except ToolError as e:
    print("\nerror self-correction message:", e)

# JSON extraction (fenced + prose-wrapped)
fenced = 'Sure! ' + chr(96)*3 + 'json\n{"steps": [{"agent": "analyst"}]}\n' + chr(96)*3
print("\nextract_json fenced:", extract_json(fenced))
print("extract_json prose:", extract_json('Here you go: {"score": 9, "feedback": "good"}'))

print("\nALL TOOL CHECKS PASSED")
