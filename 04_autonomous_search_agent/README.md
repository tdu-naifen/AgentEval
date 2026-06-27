# 04 — Autonomous Search Agent: tools + a goal → act until a TERMINAL STATE

> **Run it:** `uv run python 04_autonomous_search_agent/run.py` (~1–2 min)
> Force the deterministic fallback: `uv run python 04_autonomous_search_agent/run.py --fallback`

This folder is **both a runnable demo and the interview script** for the single
hardest question about autonomy: *if the model decides what to do, how do you
guarantee it stops?* The answer is an **explicit terminal predicate** plus a
**budget** — defined **before** the model is allowed to drive.

**The search problem:** start from an alert (a *symptom*) and walk a graph of
incident documents — `expand` a node to reveal its neighbors, `inspect` a node to
read it and test the goal — until you reach the **root-cause postmortem** that
satisfies every constraint, or you run out of budget.

This is the folder-02 agent **upgraded with a crisp goal and a halting guarantee**.
Folder 02 retrieves freely; here the agent drives a *bounded state-space search*
that **provably terminates**.

---

## The state space and the terminal predicate (the heart of it)

- **Nodes** = the 43 corpus docs. **Edges** = a shared *domain* tag (cpu↔cpu,
  shard↔shard), so a neighbor is a topically-related doc. (`search_space.py`)
- **Goal = constraint satisfaction.** A node is the goal **iff all three hold**:

  ```
  is_terminal(node) ⇔  C1: node.type == "postmortem"
                  AND  C2: node.body has a "Root Cause" section
                  AND  C3: node is tagged with the symptom's domain
  ```

- **`is_terminal` lives in the harness, not the model.** The agent can *claim* a
  node is the goal (`mark_done`), but the harness re-checks the predicate and
  **refuses a false claim** — you cannot fake "done." (Termination's version of
  the action whitelist.)

## The budget (why it provably halts)

Two dimensions, both enforced **in the tool layer** (`search_session.py`) so they
hold no matter who drives the loop:

| Budget | Charged by | Halts because |
|---|---|---|
| **`max_steps`** | every `expand`/`inspect`/`mark_done` call | the frontier is finite and each step is charged → the loop can only run N times |
| **`max_tokens`** | every `inspect` (a real body read) | the expensive reads are capped → a few inspects can end a run even within the step cap |

When either runs out, the loop **gives up cleanly and reports best-so-far** — the
closest near-miss it actually inspected.

---

## What you'll see on screen — two runs, same machinery, one variable

The demo runs the **identical** agent twice; only the `(symptom, goal)` differs.

**Scenario A — SUCCESS** (CPU root cause exists and is reachable):

```
step 1: SEARCH_STATE                          [step 0/7 · tokens 0/6000]
step 2: EXPAND     alert_high_cpu  -> revealed 5 nodes (incl. a cpu_cooler distractor)
step 3: INSPECT    postmortem_cpu_runaway (+205 tok): C1=ok C2=ok C3=ok → all satisfied
step 4: MARK_DONE  postmortem_cpu_runaway -> ACCEPTED: terminal predicate satisfied
STOP CONDITION: ✅ GOAL REACHED — harness verified is_terminal before accepting.
```

The agent **skips the planted `cpu_cooler_buying_guide` distractor** (it shares the
`cpu` tag and sits one hop away) and drills straight to the postmortem.

**Scenario B — BUDGET EXHAUSTION** (no disk-domain postmortem exists in the corpus):

```
step 2–5: EXPAND   alert_disk_full → disk runbooks → shard_restart_e1342
step 6:   INSPECT  postmortem_shard_e1342 (+126 tok): C1=ok C2=ok C3=MISS → not the goal
step 7:   EXPAND   postmortem_shard_e1342 -> (none new)   [step 6/6 · tokens 126/6000]
STOP CONDITION: ⛔ BUDGET EXHAUSTED — the loop halted itself (provably).
  Best-so-far: postmortem_shard_e1342 (2/3 constraints) — closest lead; a human picks this up.
```

The agent **genuinely explores**, finds a real postmortem that fails exactly one
constraint (wrong domain), exhausts its 6-step budget, and **hands back its best
lead instead of crashing or looping forever.** (Exact steps vary run to run — that
variance is itself a lesson; see "Why not the alternative.")

---

## The frameworks (say these out loud)

### 1. Autonomy = a search with a terminal state
"Given tools and a goal, the model figures out the next action and acts until the
search space reaches a **terminal state**." The three tools (`expand`, `inspect`,
`mark_done`) are a closed action set over a finite graph, so "act until terminal"
is a *bounded search*, not an open-ended chat. A small, closed action set is what
makes the loop **auditable** and **halting**.

### 2. The terminal predicate is a contract you write first
The goal is **data, not vibes**: `is_terminal(node) ⇔ C1 ∧ C2 ∧ C3`, a pure
function the harness owns. The model proposes; the harness disposes. This is the
difference between "the agent said it's done" and "the system verified it's done."

### 3. The budget is the halting proof
`max_steps` bounds *how many decisions*; `max_tokens` bounds *how much it reads*.
Both are charged in the **tool layer**, so even a misbehaving or adversarial driver
halts. The budget-exhaustion path is a **first-class outcome**, not an error:
explore within budget, then degrade gracefully to best-so-far.

### 4. Guardrails, defense in depth (the leash)

| Guardrail | Where | What it prevents |
|---|---|---|
| **Terminal predicate** (`is_terminal`, re-checked in `mark_done`) | tool layer | the model declaring victory on a non-goal node |
| **Inspect-before-done** | tool layer | certifying a root cause it never read (forces the token cost) |
| **Step budget** (`max_steps`) | tool layer **+** copilot `--max-autopilot-continues` | a runaway loop; it provably halts |
| **Token budget** (`max_tokens`) | tool layer | unbounded expensive reads; the cost ceiling |
| **Backbone call backstop** (`CorpusTools(max_calls)`) | shared tool layer | a last-resort `BudgetError` if our caps are bypassed |

---

## 金句 (the one-liner)

> **"Autonomy is only safe with a stop condition — I define the terminal predicate
> and the budget *before* I let the model drive."**

Supporting line:

> **"Budget exhaustion isn't a failure mode, it's a designed one: explore within
> the budget, then degrade to the best lead and hand off to a human."**

---

## Why not the alternative?

**Why not let the model decide it's done?** Because "done" is the one decision you
can't delegate — a model that grades its own homework will. We let the model
*propose* `mark_done` but the **harness verifies `is_terminal`**; in Scenario B the
agent never gets to claim success because no node satisfies the predicate, and the
budget — not the model — ends the run.

**Why not just a step cap (no token cap)?** Because steps and cost aren't the same
currency. One `inspect` of a huge document can blow your latency/$ budget inside a
tiny step count. Two dimensions catch both runaway *iteration* and runaway *spend*.

**Why not a hard-coded BFS instead of an LLM?** A BFS would *also* halt — but it
can't read a document and judge "this is the root cause," and it can't skip a
lexically-similar distractor by *meaning* (the `cpu_cooler` trap). The model buys
**judgment at each node**; the harness supplies the **halting guarantee** the model
can't be trusted to provide. You pay for autonomy only where judgment is needed and
fence it everywhere else.

**The price of autonomy is visible here:** run the demo twice and the
budget-exhaustion path explores a different number of nodes each time. **The agent
spends predictability to buy adaptivity** — so you bound it with the leash above.
(Folder 06 measures that pipeline-vs-agent trade-off head-to-head.)

---

## Tie-in: a Datadog auto-investigation

This is a scale model of an **auto-investigation / Bits AI agent** that, given an
alert, **explores telemetry until it pins a root cause or hits its budget**: it
pivots from the alert to correlated metrics, drills into the implicated service's
logs and traces (`expand`/`inspect` over a dependency/telemetry graph), and stops
when it finds the offending change — or, when the signal isn't there, **returns its
best lead and a "budget exhausted, here's where I'd look next" hand-off** instead of
spinning. The terminal predicate ("a change that explains the SLO breach") and the
budget (query count / token / wall-clock) are exactly what keep such an agent from
running up an unbounded bill on an un-rootcauseable incident.

---

## Which integration path the demo uses, and why

Two implementations behind the same observation/trace model (the same honest-demo
philosophy as folder 02):

- **PRIMARY — real `copilot ↔ MCP` (`copilot_mcp_agent.py` + `search_mcp_server.py`),
  used by default.** Folder 02 points copilot at the *shared* corpus MCP server;
  this folder's tools (`expand`/`inspect`/`mark_done`) are a **distinct search
  problem** not on that server — and we must not modify `00_shared` — so we ship a
  **second, folder-local MCP server**. We launch copilot in autopilot against it
  (`--additional-mcp-config @… --disable-builtin-mcps --deny-tool shell/write
  --max-autopilot-continues`), let it drive its own loop, and observe by parsing the
  `-p --output-format json` JSONL (`tool.execution_start` / `…_complete`). The
  scenario (symptom/goal/budget) is injected into the server via env vars. **Verified
  end-to-end on copilot CLI 1.0.65** — copilot really decides and really calls the
  tools.

- **FALLBACK — in-process observed loop (`agent.py`), forced with `--fallback`.**
  Our code asks `shared.llm.ask_json` for each `{action, target, reason}` and
  applies it to the **same** `SearchSession`. Same tools, same terminal predicate,
  same budget — both paths call the identical logic in `search_session.py`. Used
  automatically if the primary path can't drive (copilot offline, MCP/flags drift).

The demo prints **`Integration path used: COPILOT-MCP`** (or `OBSERVED-LOOP`) per
scenario so the screen is always honest about which ran. A runnable, honest demo
beats a broken "pure" one (spec §6).

---

## Files

| File | Role |
|---|---|
| `run.py` | Orchestrator: run both scenarios (success + budget-exhaustion), narrate, trace. Tries primary, falls back, always demos. |
| `search_space.py` | The **state space** + the **terminal predicate** (`SearchGraph`, `Goal`, `is_terminal`). The reachability honesty-check lives here. |
| `search_session.py` | The **tool layer**: `expand`/`inspect`/`mark_done` + all guardrails (step/token budget, terminal verification, inspect-before-done). Framework-free, used by both paths. |
| `agent.py` | **Fallback** path: the in-process observed loop (`ask_json` → tool → trace). |
| `search_mcp_server.py` | **Primary** path's tool surface: the search tools over an MCP stdio server copilot drives. |
| `copilot_mcp_agent.py` | **Primary** path's driver: launch copilot against the folder-local MCP server; parse its JSONL into observed steps. |
| `notes-map.md` | Map from this folder to the interview-note sections. |

The run writes a JSONL trace to `00_shared/traces/autonomous_search-<id>.jsonl`
(`scenario → input → tool_call* → scenario_result → trace_end`, with the
integration `path` recorded) for folders 03 (eval) and 06 (pipeline-vs-agent).

## Quick verify

```bash
uv run python 04_autonomous_search_agent/run.py               # primary copilot<->MCP (~1-2 min)
uv run python 04_autonomous_search_agent/run.py --fallback    # deterministic in-process loop
uv run python 04_autonomous_search_agent/search_space.py      # predicate + reachability honesty-check
uv run python 04_autonomous_search_agent/search_session.py    # tool layer: every guardrail fires
uv run python 04_autonomous_search_agent/search_mcp_server.py # MCP server SMOKE OK (no copilot)
uv run python 04_autonomous_search_agent/copilot_mcp_agent.py # primary loop in isolation
```
