# notes-map.md — 06_pipeline_vs_agent → interview topics

How this folder's code maps to the interview-note sections it is meant to cover.
Each row: the concept, where it lives in the code, and the one-line talking point.

## Primary coverage

### §4 — Architecture choice: pipeline vs agent
- **Concept:** who owns the control flow — code (pipeline) or model (agent) — and
  how to decide. Default to a pipeline; upgrade to an agent only when the task needs
  *dynamic next-step decisions*.
- **Where in code:**
  - `pipeline.py :: run_pipeline` — fixed `retrieve → synthesize → validate`; the
    model gives judgment at one point but never decides *what to do next*.
  - `agent.py :: run_agent` — the model emits one tool decision per step and fires
    the terminal `mark_done`; the control flow is model-owned and variable.
  - `run.py :: _print_table / _print_conclusion` — the side-by-side that makes the
    default + upgrade-trigger a data-backed claim.
- **Talking point:** "Pipeline and agent differ only in who sequences the steps. I
  default to the pipeline and move the *one* step that needs open-ended exploration
  to an agent — not the whole task."

### §7 — Cost / latency / correctness trade-off (at scale)
- **Concept:** the four scoping dimensions (user / latency / correctness / cost) made
  measurable, plus **predictability** as the agent's hidden tax.
- **Where in code:**
  - `common.py :: LLMMeter` — counts LLM round-trips (== copilot premium requests,
    verified usage.premiumRequests==1/call) and approximate tokens: the **cost** axis.
  - `measure.py :: measure_variant / VariantStats` — wall-clock **latency** (median +
    jitter), **predictability** (`distinct_signatures`, `consistency`, fixed-vs-
    variable call count), all over **N=3** runs.
  - `common.py :: grade` — deterministic golden-set **quality** score (no judge call,
    keeping the measurement economical).
- **Talking point:** "Agent cost is *variable* — its call count is data-dependent —
  so at millions of events a 4× call multiplier is a 4× bill and a 4× latency budget.
  I forecast and regression-test the predictable pipeline; I reserve the agent for the
  rare open-ended path."

## Supporting / reused concepts

### §2 loop — Ingest → Retrieve → Reason → Validate → Surface → Learn
- Both variants run the full loop; the trace step names (`retrieval`, `prompt`,
  `tool_call`, `validation`) follow the loop convention. `run.py`'s table is the
  **Surface** stage; the per-variant JSONL traces are the **Learn** raw material.

### §3.2 — Observe the agent loop over MCP tools
- `agent.py` drives `shared.mcp_tools.tools.CorpusTools` and logs every tool call to
  a trace (`00_shared/traces/06_agent-*.jsonl`), satisfying "observe the loop". Uses
  the documented observed-`ask_json` fallback (labeled in `agent.py :: AGENT_PATH`).
- Guardrails reused: `CorpusTools.max_calls` step cap + the loop's own `_MAX_STEPS`
  (defense in depth) and the explicit `mark_done` terminal predicate.

### §3.3 — Retrieval (shared substrate, not the lesson here)
- `common.build_index` builds the whole-doc hybrid index (BM25 + dense + RRF) once and
  shares it, so retrieval is held constant across both variants — the comparison
  isolates control flow. Hybrid surfaces the rare code `E1342` for free (BM25's win).

### §5.1 — Teaching-comment convention
- Every module carries a purpose/concept/loop-stage/note-section docstring; functions
  document what + why + the trade-off; inline comments explain *why*, not *what*.

## Cross-folder links
- **02_auto_rag_agent / 04_autonomous_search_agent** — where an agent is the *right*
  call (the "what do I fetch next" step genuinely needs the model). This folder is the
  control experiment that justifies *not* defaulting to them.
- **01_rag_pipeline** — the fixed-pipeline pattern in full; `pipeline.py` is its
  minimal single-task form for the comparison.
- **03_eval_hierarchy** — owns LLM-as-judge; this folder deliberately uses a cheap
  deterministic grader instead to stay economical.
