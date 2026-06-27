# notes-map.md — 02_auto_rag_agent → interview topics

How this folder maps to the interview-note sections and the design spec. Use it to
jump from a concept you're asked about to the exact code/output that demonstrates it.

| Interview topic | Where in this folder | One-line proof |
|---|---|---|
| **Context Gathering** | `observed_agent._decide_prompt` / the live loop in `copilot_mcp_agent` | The agent retrieves, decides *what it still needs*, fetches that, and repeats — it is not a single static top-k pull. |
| **LLM-as-Actor** | the six MCP tools driven by copilot (`copilot_mcp_agent.run_agent`) | The model chooses + sequences *actions* from a typed tool menu, not just text. |
| **Progressive disclosure** | tool tiers L1/L2/L3 (`agent_trace.DISCLOSURE_LEVEL`); `analyze()` token economy | Trace proves it triaged on cheap summaries and paid for only the bodies it justified (`tokens_avoided`). |
| **Agent guardrails** | `run._prove_guardrails_offline` + organic firing in STEP 2; tool layer in `00_shared/mcp_tools/tools.py` | Whitelist refusal, dry-run gate, step/continue cap, terminal `mark_done` — all shown firing. |
| **Pipeline vs agent (when to upgrade)** | README "Why not the alternative"; run-to-run call-count variance | Upgrade only the dynamic "what to fetch next" step; the variance is the predictability you spend. |
| **Observability / tracing** | `run.py` `start_trace("auto_rag_agent")` → JSONL | Every tool call is a typed `tool_call` step; analysis + validation are recorded for folders 03/06. |

## Design-spec references

- **§3.2 — Agent loops run copilot-side, observed.** The primary path
  (`copilot_mcp_agent.py`) is the literal implementation: copilot drives its own
  ReAct loop over our MCP tools; we observe via the `-p … --output-format json`
  JSONL stream and trace each call. We do **not** hand-roll the loop.
- **§4 / 02_auto_rag_agent.** This folder's spec entry — Context Gathering +
  LLM-as-Actor, progressive disclosure via `search_corpus`/`get_doc_summary` →
  `get_doc`, action tools with an approval/dry-run gate, and the guardrail set
  (whitelist, step cap, terminal). All present and demonstrated.
- **§3.1 — two transports, one facade.** The fallback (`observed_agent.py`) uses
  `shared.llm.ask_json` (pinned to the `oneshot` transport for reproducible
  decisions) — structured output as the Reason door.
- **§5.1 — teaching-first comments.** Every module carries a purpose+concept+
  loop-stage+note-section docstring; functions document what+why+trade-off;
  inline comments explain *why*, not *what*.

## The Ingest → Retrieve → Reason → Validate → Surface → Learn loop

- **Ingest / Retrieve** — supplied by `00_shared` (corpus + hybrid retrieval);
  surfaced to the agent through `search_corpus` (L1).
- **Reason + Act** — the copilot-side (or in-process) agent loop choosing tools.
- **Validate** — the **dry-run gate** previews an action without executing it; the
  run's own `validation` step checks the agent reached `mark_done` *and* opened ≥1
  full doc.
- **Surface / Learn** — the narrated stdout walkthrough + the JSONL trace
  (`00_shared/traces/auto_rag_agent-<id>.jsonl`) that folders 03 and 06 consume.

## Cross-folder links

- **01_rag_pipeline** — the *fixed pipeline* this folder upgrades from (the "why
  not the alternative" baseline).
- **04_autonomous_search_agent** — extends the same MCP loop to a search problem
  with an explicit terminal predicate + a budget-exhaustion path.
- **05_validation_chain** — generalizes the dry-run gate into the full validation
  ladder (schema → replay → judge → human).
- **06_pipeline_vs_agent** — measures the pipeline-vs-agent trade-off this folder
  argues qualitatively (latency, cost, predictability, quality).
- **07_safety_guardrails** — the action whitelist here is the same mechanism that
  neutralizes the planted prompt-injection doc there.

## Quick verify

```bash
uv run python 02_auto_rag_agent/run.py              # primary copilot↔MCP path (~1 min)
uv run python 02_auto_rag_agent/run.py --fallback   # deterministic in-process path
uv run python 02_auto_rag_agent/observed_agent.py   # fallback loop in isolation
uv run python 02_auto_rag_agent/copilot_mcp_agent.py # primary loop in isolation
```
