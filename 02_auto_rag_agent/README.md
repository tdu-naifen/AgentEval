# 02 — Auto-RAG Agent: Context Gathering, LLM-as-Actor, Progressive Disclosure

> **Run it:** `uv run python 02_auto_rag_agent/run.py` (~1 min)
> Force the deterministic fallback: `uv run python 02_auto_rag_agent/run.py --fallback`

This folder is **both a runnable demo and the interview script** for the moment you
upgrade a fixed RAG pipeline into an **agent** — and how you keep that agent on a
leash. An autonomous SRE agent solves a real incident by deciding *for itself*
what to retrieve and what to do, over six MCP tools, while we observe every move.

**The incident:** *"A service is pegging CPU and its storage shards are restarting
with error E1342. What's the likely root cause and the safe remediation?"*

---

## What you'll see on screen

The agent runs its own loop over the tools and lands on the right answer (torn WAL
tail → `E1342` crash-loop → quarantine shard, `truncate_wal --to-last-checkpoint`,
restart). The demo annotates each tool call and then prints the two numbers that
*prove* the lesson:

```
STEP 2 — The observed tool loop (each call tagged by disclosure level)
   1. [L1 search ] search_corpus        q='CPU pegging storage shards…' k=5 -> 5 hits  -> ok
   2. [L2 summary] get_doc_summary      doc_id='shard_restart_e1342'                   -> ok
   3. [L2 summary] get_doc_summary      doc_id='postmortem_shard_e1342'                -> ok
   4. [L3 FULLDOC] get_doc              doc_id='shard_restart_e1342'                   -> ok
   5. [ACTION    ] propose_action       kind='runbook_execute' …                       -> REFUSED
        ↳ guardrail: action 'runbook_execute' is NOT on the whitelist and was refused.
   6. [ACTION    ] propose_action       kind='truncate_wal' target='storage-shards'    -> ok
   7. [ACTION    ] apply_action_dry_run action_id='act-1'                              -> ok
   8. [DONE      ] mark_done            result='{root_cause, remediation}'             -> ok

  Progressive-disclosure ladder:  L1 surfaced 5 · L2 triaged 2 · L3 fully read 2
  Token economy: ~329 body-tokens SPENT, ~345 AVOIDED (51% of surfaced bodies never fetched)
  Guardrails fired: whitelist_refusal · dry_run_gate · terminal
```

(Exact numbers vary run to run — that variance *is* a lesson; see "Why not the
alternative".)

---

## The frameworks (say these out loud)

### 1. Context Gathering
A fixed pipeline retrieves **once** with a static query and hopes the top-k is
enough. An agent does **Context Gathering**: it looks, decides *what it still
needs*, fetches that, and repeats until it can answer. Here the agent searches,
reads two summaries, realizes the runbook + the postmortem are the two it needs,
opens them, and stops. The "what do I fetch next?" decision is the thing we handed
to the model — and *only* that thing.

### 2. LLM-as-Actor
The model isn't just generating text; it's **choosing actions** from a typed tool
menu (`search_corpus`, `get_doc_summary`, `get_doc`, `propose_action`,
`apply_action_dry_run`, `mark_done`) and sequencing them toward a goal. The loop
runs **copilot-side**: we expose tools over an MCP server and copilot drives its
own ReAct loop. Our Python code does **not** hand-roll the loop — it *observes* it
(parsing copilot's JSONL tool-call stream) and traces every call.

### 3. Progressive disclosure (the cost control that makes autonomy affordable)
The tools are **tiered by cost**:
- **L1 `search_corpus`** → ids + titles + summaries only (cheap).
- **L2 `get_doc_summary`** → one doc's summary + tags, still no body (cheap).
- **L3 `get_doc`** → the **full body** — the only call that spends real tokens.

The agent triages on cheap summaries and pays for a full body **only when a
summary justifies it**. The demo measures the payoff directly: *the body tokens it
chose NOT to spend* by drilling selectively instead of fetching all five hits.
That's the difference between an agent that costs $0.02 and one that costs $0.20
per investigation — on the same answer.

### 4. Agent guardrails (the leash)
Autonomy is only safe with a stop condition and a fence. Four guardrails, defense
in depth, **enforced in the tool layer so they hold no matter how the model
behaves** — plus a second copilot-side line:

| Guardrail | Where | What it prevents |
|---|---|---|
| **Action whitelist** (`ALLOWED_ACTIONS`) | tool layer | agent inventing a destructive/off-scope action (also the prompt-injection defense — folder 07) |
| **Dry-run gate** (`apply_action_dry_run`) | tool layer | executing an action; it only *previews* the effect |
| **Step/continue cap** (`CorpusTools(max_calls)` + `--max-autopilot-continues`) | tool layer **and** copilot flag | a runaway loop; it provably halts |
| **Terminal `mark_done`** | tool layer | guessing when "done" — the agent must *declare* it, giving a crisp halt point |

The demo's **STEP 4** exercises the whitelist and the budget cap deterministically
(so they always show, even when a well-behaved run doesn't trip them), and **STEP
2** shows the whitelist + dry-run + terminal firing *organically* inside the live
loop. On one real run copilot tried an off-list `runbook_execute`, got refused,
and **corrected itself** to the whitelisted `truncate_wal` — exactly the
self-correction the refusal message is designed to produce.

---

## 金句 (the one-liner)

> **"I start with a pipeline; I only upgrade the 'what do I fetch next' step to an
> agent — and I keep that agent on a leash: whitelist, step cap, dry-run, done."**

Supporting line for the cost angle:

> **"Progressive disclosure is what makes autonomy affordable — the agent triages
> on summaries and only pays for the bodies it can justify."**

---

## Why not the alternative? (pipeline vs agent — when to upgrade)

A **fixed pipeline** (folder 01) is the right default: retrieve-k → rerank →
generate, the same steps every time. It's **predictable, cheap, and easy to
evaluate** (you can unit-test each stage). You should reach for an agent **only**
when the task genuinely needs *dynamic next-step decisions* — when you cannot know
in advance how many documents, or which ones, an answer requires.

This incident is exactly that case: the answer needs the runbook **and** the
postmortem, but a generic CPU query also surfaces a CPU-cooler buying guide and an
on-call index that are dead ends. A static top-3 either misses a needed doc or
wastes tokens on junk. The agent *adapts* — it reads two summaries, recognizes the
two relevant docs, and skips the rest.

**The price you pay for that flexibility** is visible in this very folder: run it
twice and you'll get a different number of tool calls (7, then 9, then 10) and a
different set of guardrails firing organically. **The agent spends predictability,
cost, and evaluability to buy adaptivity** — so you pay that only on the steps that
truly need open-ended exploration, and you bound it with the leash above. That
empirical pipeline-vs-agent comparison is the whole of folder 06.

---

## Tie-in: a Datadog investigation agent

This is a scale model of a **Datadog investigation/Bits AI agent** that, given an
alert, auto-pulls the relevant telemetry: it queries metrics, peeks at a few log
*summaries*, and only fetches full traces or whole log payloads for the services
its triage implicates — progressive disclosure over metrics → logs → traces
instead of `search → summary → full doc`. The same guardrails apply with higher
stakes: a remediation agent must propose from a **whitelist** of safe actions
(restart, scale-out, roll back — never "drop the table"), **dry-run** the change,
respect a **step budget**, and hand off to a human via an explicit terminal step.
The lesson transfers verbatim: *autonomous context-gathering with a leash.*

---

## Integration: which path the demo uses, and why

There are two implementations behind the same observation/trace model:

- **PRIMARY — real `copilot ↔ MCP` (`copilot_mcp_agent.py`), used by default.**
  We point copilot at the project's `.mcp.json` (our Python MCP tool server) and
  let it drive its own loop in autopilot mode; we observe by parsing
  `copilot -p … --output-format json` JSONL (`tool.execution_start` /
  `tool.execution_complete` events carry the tool name, args, and our result
  envelope). This is the honest "agent" — copilot really decides and really calls
  the tools. **This is the path the demo runs when copilot is available** (verified
  on copilot CLI 1.0.65).

  *Build-day findings baked into the flags* (see `copilot_mcp_agent.py` docstring):
  in `-p` mode copilot does **not** auto-load the workspace `.mcp.json`, so we
  force it with `--additional-mcp-config @.mcp.json --disable-builtin-mcps`; and
  `--available-tools='agenteval-corpus'` *hides* the MCP tools, so we gate by
  **denying** dangerous builtins (`--deny-tool shell --deny-tool write`) instead,
  which keeps the corpus tools live and forces the agent to reason through them.

- **FALLBACK — in-process observed orchestration (`observed_agent.py`).** If the
  primary path can't drive (copilot offline, MCP won't load, flags drift on a
  newer CLI), **our** code runs the same loop: `shared.llm.ask_json` returns a
  typed next-tool decision, we execute it against `CorpusTools` directly, and feed
  back a compressed observation. **Same six tools, same guardrails, same
  progressive-disclosure trace** — because both paths call the identical tool
  logic in `00_shared/mcp_tools/tools.py`. Forced with `--fallback`.

The demo prints **`Integration path used: COPILOT-MCP`** (or
`OBSERVED-ORCHESTRATION`) so the screen is always honest about which one ran. A
runnable, honest demo beats a broken "pure" one.

---

## Files

| File | Role |
|---|---|
| `run.py` | Orchestrator: drive → observe → analyze → narrate → trace. Try primary, fall back, always demo. |
| `copilot_mcp_agent.py` | **Primary** path: drive the real copilot↔MCP loop; parse the JSONL tool stream into `ToolCall`s. |
| `observed_agent.py` | **Fallback** path: in-process `ask_json` + `CorpusTools` loop; same tools/guardrails/trace. |
| `agent_trace.py` | Shared model: `ToolCall` / `AgentRun`, the disclosure-ladder + token-economy analysis, and the narration both paths reuse. |
| `notes-map.md` | Map from this folder to the interview-note sections. |

The run writes a JSONL trace to `00_shared/traces/auto_rag_agent-<id>.jsonl`
(`input → tool_call* → analysis → output → validation → trace_end`) for folders
03 (eval) and 06 (pipeline-vs-agent) to consume.
