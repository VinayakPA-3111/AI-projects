# Prompting and Agent Design Notes

## Planning

A planner that emits structured JSON steps is easier to log, test, and debug
than free-form ReAct loops. Limit plans to 1-4 steps so small local models
(3B) can follow them reliably.

## Critic loop

Have an independent critic score the draft from 0-10. Scores below the
threshold feed actionable feedback back into the next planning call — this
Reflexion-style loop fixes most factual errors in a single retry.

## Tool errors are observations

Never crash the pipeline on a tool failure. Pass the error message back to the
agent ("TOOL ERROR: no column 'Regions' — available columns: [...]") so it can
correct the arguments on the next attempt.

## JSON extraction

Models wrap JSON in fences or prose. Strip ``` fences, then slice from the
first { to the last } before json.loads. Always parse defensively.
