# AgentEval — LLM Systems Interview Lab

**Design spec — 2026-06-26**

## 1. Purpose

A teaching repository that prepares for a Datadog-style "LLM systems design + project deep-dive"
interview round. Every folder is **both a runnable demo and an interview talking-point sheet**: the
code proves a concept empirically, and the folder's `README.md` doubles as the script for explaining
that concept out loud (the framework, the trade-off, and the "why not the alternative" line).

The repo is organized around the interview's six-stage loop —
**Ingest → Retrieve → Reason → Validate → Surface → Learn** — and the four scoping dimensions
**user / latency / correctness / cost**.

### Non-goals (explicit scope cuts)

- No fine-tuning, no multi-model routing, no production serving infrastructure.
- No cloud deployment, no hosted vector DB, no paid embedding/LLM APIs.
- Not a published/installable package for *external* projects; it is a self-contained study lab
  (folders do import the in-repo `00_shared` backbone — that is internal, not a public API).
- Folders favor clarity over completeness — each demo runs in roughly a minute and fits in one screen of mental context.

## 2. Environment (verified 2026-06-26)

| Resource | Status | Consequence for design |
|---|---|---|
| `copilot` CLI 1.0.65 | Installed, GitHub-authed | **The LLM brain.** No API keys needed. |
| `copilot --acp` | Verified: returns JSON-RPC `initialize` with session + streaming + MCP capabilities | Backbone integration: a Python client spawns it and drives it over stdio. |
| API keys (OpenAI/Anthropic/etc.) | All unset | Cannot use hosted models or hosted embeddings. copilot is the only LLM. |
| ollama / LM Studio | Not present / not running | No local OpenAI-compatible server available by default. |
| Embedding model / vector DB | None installed | We install a torch-free dense embedder + a transparent numpy store. |
| Python | 3.14.3 + uv 0.10.10 | New runtime → torch/FAISS wheels may be missing; avoid them. |
| Installed venv pkgs | langchain, langgraph, langfuse 4.6, openai, litellm, tiktoken | Reuse `tiktoken` for token counting; Langfuse optional for tracing. |
| Prior repo | Langfuse eval POC; examples staged-deleted but recoverable from `git show HEAD:` | Seed the eval folder from the recoverable `04_llm_as_judge.py`. |

### copilot integration facts (from `copilot help`)

- **ACP mode**: `copilot --acp` speaks JSON-RPC 2.0 over stdio. Advertised capabilities:
  `loadSession`, `sessionCapabilities.list`, `promptCapabilities.embeddedContext`,
  `mcpCapabilities: { http: true, sse: true }`.
- **One-shot mode**: `copilot -p "<prompt>" --output-format json --silent --allow-all-tools`
  emits JSONL (one JSON object per line) and exits. This is the robust fallback for any case
  where a persistent ACP session is overkill or flaky.
- **MCP**: copilot loads MCP servers from `~/.copilot/mcp-config.json`, `.mcp.json`, or
  `.github/mcp.json`, and can be given them per-session. Tools can be gated with
  `--allow-tool`, `--deny-tool`, `--available-tools`, `--excluded-tools`.
- **Autonomy controls**: `--mode {interactive,plan,autopilot}`, `--max-autopilot-continues <n>`,
  `--no-ask-user`, `--effort <level>`.
- **BYOK** (reverse direction, documented but unused here): copilot can dial *out* to an
  OpenAI/Anthropic-compatible URL via `COPILOT_PROVIDER_BASE_URL`. Not our path.

## 3. Architecture overview

```
AgentEval/
  00_shared/                 # backbone imported by every folder
    copilot_acp.py           # JSON-RPC stdio client for `copilot --acp`
    copilot_oneshot.py       # `copilot -p ... --output-format json` fallback wrapper
    mcp_tools/               # Python MCP server exposing retrieve + action tools
      server.py
      tools.py
    retrieval/
      chunk.py               # fixed / recursive / structural chunkers
      embed_dense.py         # torch-free dense embedder (fastembed or model2vec)
      embed_light.py         # BM25 / TF-IDF lexical retriever
      store.py               # numpy brute-force cosine store (transparent, no FAISS)
      hybrid.py              # reciprocal-rank fusion + optional rerank
    corpus/
      docs/                  # ~30-50 synthetic SRE/Datadog markdown docs
      golden.jsonl           # eval set: query -> {relevant_doc_ids, expected_answer/rubric}
    llm.py                   # thin ask()/ask_json() facade over copilot (acp | oneshot)
    trace.py                 # lightweight JSONL trace writer (optional Langfuse passthrough)
  01_rag_pipeline/
  02_auto_rag_agent/
  03_eval_hierarchy/
  04_autonomous_search_agent/
  05_validation_chain/
  06_pipeline_vs_agent/
  07_safety_guardrails/
  README.md                  # repo map + the 30-second scoping checklist
```

### 3.1 How Python talks to copilot — two transports, one facade

`00_shared/llm.py` exposes a stable API the folders use:

- `ask(prompt: str) -> str` — single reasoning turn, returns text.
- `ask_json(prompt: str, schema: dict) -> dict` — forces and validates structured output.

Behind the facade, two implementations:

1. **`copilot_acp.py` (primary, honors the chosen design):** spawns `copilot --acp`, performs
   `initialize → session/new`, sends `session/prompt`, consumes streamed `session/update`
   notifications until turn-end, and returns the assembled result. A persistent session lets the
   agent folders keep context across steps and lets us **observe** copilot's own tool-calling loop.
2. **`copilot_oneshot.py` (fallback):** runs `copilot -p ... --output-format json` and parses the
   JSONL. Always works; used when a folder just needs one deterministic call or when ACP transport
   is unavailable.

The facade selects ACP by default and falls back to one-shot on connection failure, so every demo
runs even if ACP behaves differently than probed.

### 3.2 Agent loops run **copilot-side** (chosen design)

For the agent folders, copilot drives its own ReAct loop over tools we expose via the Python **MCP
tool server** (`00_shared/mcp_tools/`). We do not hand-roll the loop in Python. Instead we:

- Expose tools: `search_corpus`, `get_doc(id)`, `get_doc_summary(id)` (progressive disclosure),
  `propose_action`, `apply_action_dry_run`, and a terminal `mark_done(result)` tool.
- Let copilot decide which tools to call and when to stop.
- **Observe** the loop by streaming ACP `session/update` events (or parsing `-p` JSONL), writing
  each tool call/result to a trace via `trace.py`.
- Enforce guardrails in the tool layer (budgets, whitelist, terminal predicate) **and** via copilot
  flags (`--available-tools`, `--deny-tool`, `--max-autopilot-continues`, `--no-ask-user`).

**Build-day verification item:** confirm the MCP transport copilot accepts for our Python server
(stdio entry in `.mcp.json` vs http/sse via ACP `mcpCapabilities`). The `-p` + JSONL path is the
guaranteed fallback for trace capture if live ACP observation is awkward.

### 3.3 Retrieval — dense + light, and *when to use which*

Both are installed. The point is not "dense is better" — it is **picking the right tool per query
shape**, demonstrated empirically on a corpus with planted collisions.

- **Light (BM25/TF-IDF)** — exact token / rare-identifier matching. Zero download.
- **Dense (torch-free embedder)** — semantic / intent matching. Installs without torch (fastembed
  ONNX or model2vec; the embedder is pluggable so the concrete pick is a one-line swap, validated at
  build time on Python 3.14).
- **Store** — a numpy brute-force cosine `store.py` (no FAISS). At ~50 docs this is instant and the
  math is visible — better for teaching than a black-box index.
- **Hybrid** — reciprocal-rank fusion of light+dense, with an optional lightweight rerank.

The corpus plants two opposing failures so the lesson is symmetric:

| Query | Light result | Dense result | Lesson |
|---|---|---|---|
| "service pegging CPU, why?" | token `CPU` collides → returns *"choosing a CPU cooler"* (irrelevant context) | returns the CPU-saturation runbook | **dense wins on intent**; lexical "retrieval success" poisons downstream filter/generation |
| "error E1342 on shard restart" | exact-matches rare code `E1342` | smears the rare token, misses it | **light wins on exact/rare identifiers** |
| both, run through hybrid | — | — | **hybrid + rerank wins both** (the punchline) |

This directly demonstrates the candidate's point: lexical retrieval can *return a document* while the
context is semantically unrelated, so retrieval metrics look fine but the filter/answer step breaks.

### 3.4 Synthetic SRE corpus (chosen design)

~30–50 short markdown docs in `00_shared/corpus/docs/`: runbooks, alert definitions, postmortems,
config snippets, and a few deliberate "distractor" docs (the CPU-cooler buying guide, a generic glossary).
On-theme with Datadog (telemetry, alerts, remediation), fully controlled, zero external fetch.
`golden.jsonl` pairs representative queries with relevant doc IDs and either an expected answer or a
judging rubric — reused by folders 01 and 03.

## 4. Folder specs

Each folder ships: a `run.py` (runs in ~1 min), a `README.md` that *is* the interview script
(framework + 金句 + "why not the alternative"), and a `notes-map.md` linking to the interview-note
section numbers it covers.

### 01_rag_pipeline — the fixed pipeline + retrieval/chunking trade-offs

- **Concept:** Ingest → Retrieve → Reason → Validate as a *fixed, predictable* pipeline.
- **Artifacts:**
  - The **retrieval bake-off** (§3.3 table) printed side-by-side: light vs dense vs hybrid on the
    planted-collision queries, with recall@k / MRR per method.
  - A **chunking ablation:** sweep chunk size × overlap, show the effect on retrieval recall and on
    answer faithfulness; name the trade-off (small chunks = precise but context-fragmented; large =
    coherent but dilute + costly).
  - A basic generation step (copilot) with a schema/format validation gate.
- **Interview mapping:** §2 (the loop), Information Extraction, retrieval metrics, chunking trade-offs.
- **金句:** "Retrieval gives facts, reasoning gives judgment — and lexical 'success' can still hand
  reasoning the wrong facts; that's why I separate retrieval eval (recall@k/MRR) from answer eval."

### 02_auto_rag_agent — agent decides what to retrieve, progressive disclosure

- **Concept:** Context Gathering + LLM-as-Actor. The agent (copilot-side loop over MCP tools)
  decides *what it still needs*, retrieves it, and acts.
- **Progressive disclosure:** tools return titles/summaries first (`search_corpus`,
  `get_doc_summary`); the agent drills into full text (`get_doc`) only when warranted — controlling
  token cost and demonstrating the pattern.
- **Action tools:** `propose_action` / `apply_action_dry_run` with an approval gate.
- **Guardrails:** tool whitelist, step/continue cap, terminal `mark_done`. Loop is observed and traced.
- **Interview mapping:** Context Gathering, LLM-as-Actor, guardrails, progressive disclosure.
- **金句:** "I start with a pipeline; I only upgrade the 'what do I fetch next' step to an agent —
  and I keep that agent on a leash: whitelist, step cap, human fallback."

### 03_eval_hierarchy — offline/online + LLM-as-judge with failure modes

- **Concept:** the evaluation pyramid and how to evaluate without a single ground-truth answer.
- **Artifacts:**
  - **The 4-level hierarchy, each with a runnable example:**
    1. Reference-based (exact / ROUGE-style) — cheap, objective, blind to paraphrase.
    2. Task-verifiable metrics — RAG split into **retrieval** (recall@k, MRR, nDCG) and
       **generation** (faithfulness, answer-relevance); executable outputs judged by lint/dry-run.
    3. **LLM-as-judge** — rubric scoring (seeded from the recoverable `04_llm_as_judge.py`).
    4. Human eval — the calibration gold standard (simulated here with a small hand-labeled set).
  - **Offline vs online** demonstrated: offline = run the golden set as a regression gate (CI-style,
    block on regression); online = sample live traffic + feedback (simulated stream).
  - **LLM-as-judge failure modes made visible:** position bias (swap-order, average), verbosity bias
    (rubric constraint), self-preference, judge drift; report judge-vs-human agreement (Cohen's κ).
- **Interview mapping:** §5 in full.
- **金句:** "LLM-as-judge lets eval scale, but it's a biased model itself — I calibrate it against a
  small human-labeled set and report κ, and I pin the judge version."

### 04_autonomous_search_agent — tools + goal → act until terminal state

- **Concept:** given tools and a goal, the model figures out what to do and acts until the **search
  space reaches a terminal state**.
- **Design:**
  - A toy but non-trivial search problem over the corpus / a state space (e.g. "find the root-cause
    doc that satisfies constraints X,Y,Z" or a graph-walk to a goal node).
  - **Explicit terminal predicate** + budget (max steps, max tokens) — the loop provably halts.
  - copilot-side loop over MCP tools (`expand`, `inspect`, `mark_done`); each step traced.
  - Show both a success path and a budget-exhaustion path (graceful give-up).
- **Interview mapping:** agent autonomy, termination/guardrails, cost control.
- **金句:** "Autonomy is only safe with a stop condition — I define the terminal predicate and the
  budget before I let the model drive."

### 05_validation_chain — the validation ladder with fallback

- **Concept:** how to *trust* an LLM output, as a layered chain.
- **Artifacts:** generate a config/structured artifact, then run it up the ladder:
  schema/lint → unit-test/replay → LLM-judge → human, with **retry / degrade / human-handoff** on
  failure at each rung. Demonstrate a "dry-run before apply" gate for an executable output.
- **Interview mapping:** Validation stage (§2), §6 validation-as-gate.
- **金句:** "schema/lint catches the cheap errors, replay catches regressions, judge catches the
  semantic ones, human catches the rest — each rung is cheaper than the one above it failing in prod."

### 06_pipeline_vs_agent — same task, two architectures, measured

- **Concept:** the highest-frequency architecture question, made empirical.
- **Design:** one task solved twice —
  - **Pipeline:** Python orchestrates copilot in fixed deterministic steps.
  - **Agent:** copilot orchestrates the MCP tools autonomously.
  - Measured head-to-head: **latency, token cost, predictability (variance across runs), quality**.
- **Output:** a comparison table that makes "default pipeline, upgrade only when the task needs
  dynamic next-step decisions" a data-backed claim, not an assertion.
- **Interview mapping:** §4, §7 (cost/latency/correctness trade-off).
- **金句:** "Agent buys flexibility by spending predictability, cost, and evaluability — so I pay
  that only on the steps that genuinely need open-ended exploration."

### 07_safety_guardrails — privacy, injection, cost, and the safety flywheel

- **Concept:** safety/ops as first-class design, and as something that *improves over time*.
- **Artifacts:**
  - **PII redaction at ingest** (regex/entity scrub before anything reaches the model).
  - **Prompt-injection defense:** treat retrieved text as untrusted data; a planted malicious doc
    ("ignore previous instructions…") is neutralized; tool calls go through a whitelist + approval.
  - **Cost ceiling:** per-request token cap with enforced abort.
  - **The safety flywheel:** a bad case (caught by user flag / low judge score / safety alert) is
    appended to the golden set as a permanent regression case → fixed → re-tested; the rule/eval set
    only grows. Demonstrated as a small script that grows `golden.jsonl`.
- **Interview mapping:** §6 in full.
- **金句:** "Safety isn't a switch, it's a flywheel — every production failure becomes a permanent
  regression case, so the system gets monotonically harder to break."

## 5. Cross-cutting conventions

- **Language/tooling:** Python 3.14, `uv` for deps. New deps added to `pyproject.toml` and pinned
  via `uv.lock`. Prefer torch-free, wheel-available packages.
- **Determinism for demos:** fixed seeds where randomness exists; corpus and golden set are committed.
- **Tracing:** `00_shared/trace.py` writes a JSONL trace per run (input → retrieval → prompt →
  output → validation). Optional Langfuse passthrough reusing the existing `langfuse` dep, off by default.
- **Each `run.py`** prints a short, labeled, human-readable walkthrough — the demo *is* the
  explanation. No hidden output that only lives in a UI.
- **Idempotent setup:** a top-level `setup` step (documented in README) installs deps and builds the
  index; folders fail with a clear message if setup hasn't run.

### 5.1 Commenting & documentation convention (teaching-first — REQUIRED)

This repo is read far more than it is run; comments are a first-class deliverable, not an
afterthought. Every file must make a reader understand *why it exists and what it is for*, so the
file can teach the concept on its own:

- **Module docstring** at the top of every `.py`: 2–5 sentences stating (a) the file's purpose,
  (b) the interview concept it demonstrates, (c) where it sits in the Ingest→Retrieve→Reason→
  Validate→Surface→Learn loop, and (d) the note section it maps to (e.g. "§5.3 LLM-as-judge").
- **Function/class docstrings:** what it does, *why it exists*, args/returns, and the specific
  trade-off being demonstrated if any.
- **Inline comments explain "why," not "what":** at each non-obvious step, state the reasoning
  (e.g. "chunk on headings so a section's context stays intact" / "RRF fuses ranks so a doc strong
  in *either* retriever still surfaces"). Avoid comments that merely restate the code.
- **Narrated demo output:** each `run.py` prints labeled, step-by-step output so a printed run
  reads like a walkthrough of the concept, not raw dumps.
- Comments in English, concise, no dead code. Target reader: an engineer studying for this
  interview who has the spec open but not the rest of the codebase in their head.

## 6. Risks & mitigations

| Risk | Likelihood | Mitigation |
|---|---|---|
| torch/FAISS/sentence-transformers wheels missing on Python 3.14 | High | Torch-free dense embedder (fastembed/model2vec) + numpy store; embedder is pluggable; verified at build time. |
| copilot ACP streaming/tool-observation differs from probe | Medium | `-p ... --output-format json` JSONL fallback in the facade; every folder runs on the fallback alone. |
| MCP transport copilot accepts for our Python server is fiddly | Medium | Build-day verification item; if live observation is awkward, capture the loop via `-p` JSONL trace instead. |
| copilot rate limits / latency on GitHub auth | Low–Med | Cache results in demos; keep corpus + step budgets small; one-shot calls where a session isn't needed. |
| Scope creep across 7 folders | Medium | Strict per-folder "ships" list (§4); non-goals (§1) enforced; each demo ~1 min and one-screen. |

## 7. Build order

1. `00_shared` backbone (copilot facade + retrieval + corpus + golden set + trace). Everything depends on it.
2. `01_rag_pipeline` (exercises retrieval + facade end-to-end; produces the headline bake-off).
3. `03_eval_hierarchy` (reuses golden set; seeds from recoverable example).
4. `02_auto_rag_agent` then `04_autonomous_search_agent` (exercise the MCP tool server + observed loop).
5. `05_validation_chain`, `06_pipeline_vs_agent`, `07_safety_guardrails` (compose the above).

Each step is independently runnable and demoable before the next begins.

## 8. Definition of done

- All 7 folders + `00_shared` exist; each folder's `run.py` runs to completion in ~1 min using
  copilot as the only LLM and no paid API keys.
- The retrieval bake-off reproduces the CPU collision and shows hybrid fixing it.
- The eval folder runs all four hierarchy levels and reports a judge-vs-human κ.
- Each folder's `README.md` carries its framework, 金句, and "why not the alternative" line.
- Every `.py` follows the teaching-comment convention (§5.1): purpose-stating module docstring,
  docstrings on functions/classes, and "why"-focused inline comments. A reader can learn the
  concept from the file alone.
- Repo `README.md` maps folders → interview-note sections and states the 30-second scoping checklist.
