# notes-map.md — 04_autonomous_search_agent → interview topics

How this folder maps to the interview-note sections and the design spec. Use it to
jump from a concept you're asked about to the exact code/output that demonstrates it.

| Interview topic | Where in this folder | One-line proof |
|---|---|---|
| **Agent autonomy (tools + goal → act until terminal)** | the loop in `agent.run_search` / the copilot-side loop in `copilot_mcp_agent` | The model chooses each `expand`/`inspect`/`mark_done` from partial knowledge until the search reaches a terminal state — not a scripted sequence. |
| **Explicit terminal predicate** | `search_space.is_terminal` (C1∧C2∧C3); re-checked in `search_session.mark_done` | "Done" is a pure function the harness owns; a false `mark_done` is refused, so the model can't fake success. |
| **Termination / provable halting** | `search_session.Budget` + `_begin_step` (step cap) + token charge in `inspect` | Every tool call charges the budget *in the tool layer*; finite frontier + charged steps ⇒ the loop can only run N times. |
| **Cost control (the budget)** | `max_tokens` charged per `inspect` (real body read via `CorpusTools.get_doc`) | The expensive reads are capped independently of step count — the concrete latency/$ ceiling. |
| **Graceful degradation / best-so-far** | `SearchState.consider_best` + `run._verdict` budget-exhaustion branch | On budget exhaustion the agent reports the closest near-miss (2/3) instead of crashing or looping — Scenario B. |
| **Guardrails, defense in depth** | `search_session` (predicate, inspect-before-done, step/token caps) + copilot `--max-autopilot-continues`/`--deny-tool` + backbone `CorpusTools(max_calls)` backstop | Five layers; the tool-layer ones hold even if copilot flags are bypassed. |
| **Observability / tracing** | `run.py` `start_trace("autonomous_search")` → JSONL; both paths emit `tool_call` steps | Every step (state → action → result → budget) is a typed trace line, with the integration `path` recorded, for folders 03/06. |
| **Pipeline vs agent (when to upgrade)** | README "Why not the alternative"; run-to-run variance in Scenario B | Use an agent only where per-node *judgment* is needed; the harness supplies the halting guarantee the model can't. |

## Design-spec references

- **§4 / 04_autonomous_search_agent.** This folder's spec entry, implemented
  literally: a non-trivial search over a state space ("find the root-cause doc that
  satisfies constraints X,Y,Z"), an **explicit terminal predicate + budget** so the
  loop provably halts, a copilot-side loop over the tools `expand`/`inspect`/
  `mark_done`, and **both** a success path and a budget-exhaustion (graceful
  give-up) path — each step traced.
- **§3.2 — Agent loops run copilot-side, observed.** The PRIMARY path
  (`copilot_mcp_agent.py` + `search_mcp_server.py`) is the literal implementation:
  copilot drives its own loop over our folder-local MCP search server; we observe
  via the `-p … --output-format json` JSONL stream and trace each call. We do
  **not** hand-roll that loop. Guardrails live in the tool layer (`search_session`)
  and are reinforced with copilot flags.
- **§3.1 — two transports, one facade.** The FALLBACK path (`agent.run_search`)
  uses `shared.llm.ask_json` for a schema-valid `{action, target, reason}` each
  step — structured output as the Reason door, validated at the source.
- **§7 — cost / latency / correctness trade-off.** The budget *is* the cost knob;
  the run-to-run variance of the budget-exhaustion path *is* the predictability you
  spend for adaptivity. Folder 06 measures it head-to-head.
- **§5.1 — teaching-first comments.** Every module carries a purpose+concept+
  loop-stage+note-section docstring; functions document what+why+trade-off; inline
  comments explain *why*, not *what*.

## The Ingest → Retrieve → Reason → Validate → Surface → Learn loop

- **Retrieve** — `expand` reveals a node's graph neighbors (disclosure-L1, cheap);
  `inspect` performs the full body read (disclosure-L3) via the backbone
  `CorpusTools.get_doc`.
- **Reason + Act** — the copilot-side (or in-process) agent loop choosing the next
  tool from the discovered frontier and the budget that remains.
- **Validate** — `is_terminal` is the success gate; `mark_done` is refused unless
  the node was inspected *and* the predicate holds. The budget is the safety gate.
- **Surface / Learn** — the narrated stdout walkthrough (which stop condition fired)
  + the JSONL trace (`00_shared/traces/autonomous_search-<id>.jsonl`) that folders
  03 and 06 consume.

## Cross-folder links

- **02_auto_rag_agent** — the *freely-retrieving* agent this folder upgrades: same
  MCP-loop pattern, now with an explicit terminal predicate + a budget-exhaustion
  path. The progressive-disclosure cost lesson there is the `expand` (cheap) vs
  `inspect` (expensive) split here.
- **05_validation_chain** — generalizes the harness-verified `mark_done` into the
  full validation ladder (schema → replay → judge → human).
- **06_pipeline_vs_agent** — measures the predictability/cost the budget-exhaustion
  variance shows qualitatively here.
- **07_safety_guardrails** — the same defense-in-depth tool-layer philosophy; the
  budget is the "cost ceiling with enforced abort" that folder makes a safety case.

## Quick verify

```bash
uv run python 04_autonomous_search_agent/run.py               # both scenarios, primary path (~1-2 min)
uv run python 04_autonomous_search_agent/run.py --fallback    # deterministic in-process loop
uv run python 04_autonomous_search_agent/search_space.py      # terminal predicate + reachability honesty-check
uv run python 04_autonomous_search_agent/search_session.py    # tool layer: every guardrail fires
uv run python 04_autonomous_search_agent/search_mcp_server.py # MCP server SMOKE OK (no copilot)
```
