# 05 · Validation Chain — how do you *trust* an LLM's output?

> **Run:** `uv run python 05_validation_chain/run.py`
> (add `--no-llm-judge` for a zero-copilot, fully deterministic run)

## The interview answer

> *"I don't trust an LLM output with one check — I climb a **validation ladder**, cheapest
> rung first, and each rung is cheaper than the failure it prevents downstream."*

```
rung 1   schema   structural — JSON Schema           (no model, ~instant)
rung 1b  lint     domain sanity — ranges/windows      (no model)
rung 2   replay   dry-run vs known-good/known-bad     (no model, behavioural ground truth)
rung 3   judge    LLM-as-judge: semantic intent match (model — biased, so it's LAST)
rung 4   human    handoff for the high-risk residue   (people)
```

The running example is a **Datadog-style monitor config** synthesized from a natural-language
request — exactly the artifact an SRE copilot would generate before it touches production.

## Why this order (the point interviewers probe)

- **Verifiable rungs gate before the judge.** Schema/lint/replay are deterministic and need no
  model, so a config can never reach prod on a *biased* judge's word alone. The judge only runs
  once the cheap, certain checks pass.
- **Replay = dry-run before apply.** An executable artifact has a checkable ground truth: *does
  the monitor fire on the known-bad window and stay silent on the known-good one?* That catches
  the "passes schema, still operationally wrong" config (right shape, threshold too lax).
- **Errors feed the retry.** Each rung returns structured errors; on failure we re-prompt the
  generator with the exact messages so it can self-correct.
- **Fail closed, not open.** When retries don't converge we **degrade to a validated safe-default**
  monitor and **escalate to a human** — never ship the plausible-but-wrong artifact.

## What the demo shows (three control-flow paths)

| Scenario | What happens | Rung that catches it | Outcome |
|---|---|---|---|
| **A** happy path | good config | — (all pass) | `AUTO-APPLY` |
| **B** retry → repair | threshold 130 on a % metric, wrong direction | `lint` (then errors fed back) | repaired → `AUTO-APPLY` |
| **C** degrade → handoff | threshold 100, never fires | `replay` false-negative, retries exhaust | `safe-default` + `HUMAN REVIEW` |

The retry in B and the degrade in C are the part that matters: the *control flow*, not the checks.

## 金句

> *"schema/lint catch the cheap errors, replay catches the regressions, the judge catches the
> semantic ones, and a human catches the rest — each rung is cheaper than the one above it failing
> in production. And when nothing validates, I fail closed to a safe default, not open to a guess."*

## Why not the alternative

- **Why not just an LLM-judge?** A judge is itself an unevaluated, biased model (see folder 03). If
  it's your only gate, a confident-wrong config ships. Judges *supplement* verifiable checks; they
  don't replace them.
- **Why not just schema validation?** Schema proves the artifact is well-*formed*, not well-*aimed*.
  A perfectly-shaped monitor on the wrong metric or with a too-lax threshold passes schema and still
  fails in prod — that's what lint + replay + judge are for.
- **Why dry-run instead of apply-and-watch?** Applying a bad monitor to production to "see if it
  works" is the outage. Simulate against fixtures first; apply only after the ladder is green.

## Datadog tie-in

Validating a config/alert change before it hits production is the daily SRE workflow: **lint +
dry-run, then apply**, with automatic rollback behind it. The same ladder generalizes to any
LLM-generated artifact that gets *executed* (configs, IaC, queries, code).

## Files

- `validators.py` — the rungs as independent, model-free-where-possible functions + the judge.
- `ladder.py` — orchestration: climb cheapest-first, retry on failure, degrade → human handoff.
- `run.py` — narrated demo of the three scenarios; writes a `shared.trace`.
- `notes-map.md` — mapping to interview-note sections.
