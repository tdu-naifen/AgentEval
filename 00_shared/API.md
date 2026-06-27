# `00_shared` — Backbone API Reference

The shared foundation every numbered folder (`01_rag_pipeline` … `07_safety_guardrails`)
imports. This doc is the **contract**: import convention, the LLM facade, the retrieval
stack, the MCP tool server, the golden-set schema, and the trace API — all example-driven
and verified on build day (Python 3.12.13 via `uv`, copilot CLI 1.0.65).

> **Run everything with `uv run python …`** so you get the project venv (Python **3.12.13**,
> not the system 3.14). All commands below assume the repo root as the working directory.

---

## 1. Import convention (read this first)

The folders are named `00_shared`, `01_rag_pipeline`, … — none is a valid Python identifier,
so you can't `import 00_shared`. The backbone solves this with a one-time alias: importing the
`00_shared` package registers itself under the clean name **`shared`** (see
`00_shared/__init__.py`). The convention each folder follows:

**Every folder has a `run.py` executed directly**, which (a) puts the repo root on `sys.path`
and (b) imports the `00_shared` package once to install the `shared` alias. After that, import
everything from `shared.*`:

```python
# 01_rag_pipeline/run.py  (the canonical header every folder copies)
import importlib, pathlib, sys

# Repo root = parent of this folder. Put it on sys.path so `00_shared` is importable…
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
importlib.import_module("00_shared")          # …and run its __init__ to register `shared`

# From here on, use the clean alias:
from shared.llm import ask, ask_json
from shared.corpus.corpus import load_corpus, load_golden
from shared.retrieval.embed_light import BM25Index
from shared.retrieval.store import DenseStore
from shared.retrieval.hybrid import HybridRetriever
from shared.mcp_tools.tools import CorpusTools
from shared.trace import start_trace
```

Run it: `uv run python 01_rag_pipeline/run.py`

> Backbone modules that are meant to be runnable directly (`llm.py`, `copilot_acp.py`,
> `store.py`, `hybrid.py`, `mcp_tools/server.py`, `mcp_tools/tools.py`, `trace.py`) carry the
> same bootstrap so `uv run python 00_shared/<module>.py` runs their `__main__` self-test.

---

## 2. LLM facade — `shared.llm`

The one door to the LLM brain (the **copilot CLI**). Two transports behind a stable API; ACP is
tried first and falls back to one-shot on failure, so demos run even if ACP misbehaves.

```python
from shared.llm import ask, ask_json, set_transport

text = ask("Summarize CPU saturation remediation in one sentence.")     # -> str

schema = {
    "type": "object",
    "properties": {"answer": {"type": "string"}, "confidence": {"type": "number"}},
    "required": ["answer", "confidence"],
}
obj = ask_json("Is the sky blue? Give answer and confidence 0-1.", schema)  # -> dict (validated)
```

### Signatures

```python
ask(prompt: str, *, timeout: float = 120.0, transport: str | None = None) -> str
ask_json(prompt: str, schema: dict, *, retries: int = 2,
         timeout: float = 120.0, transport: str | None = None) -> dict
set_transport(name: str) -> None            # "acp" (default) | "oneshot", process-wide
```

- **`ask`** — one reasoning turn → text. Selection: ACP first, one-shot fallback on
  `ACPError`. Pass `transport="oneshot"` for a deterministic stateless call (good for an
  LLM-judge), or `transport="acp"` to force the session path.
- **`ask_json`** — forces structured output: generate → extract JSON (handles ``` fences /
  prose wrapping) → validate against `schema` (JSON Schema Draft 2020-12) → on failure, re-prompt
  the model with the **exact** validation errors, up to `retries` times. Raises `ValueError` if no
  schema-valid JSON is obtained (treat as a hard validation failure).
- **`set_transport`** — pin the transport for a whole run (e.g. folder 03 sets `"oneshot"` for
  reproducibility).

### Transports (verified end-to-end from Python on build day)

| Transport | Module | Status | Use |
|---|---|---|---|
| **ACP** (persistent JSON-RPC session) | `shared.copilot_acp` | ✅ full turn works | agent loops, multi-turn context, observing tool calls |
| **One-shot** (`copilot -p … --output-format json`) | `shared.copilot_oneshot` | ✅ always works | single deterministic call; guaranteed fallback |

Direct transport use when you need more than text:

```python
from shared.copilot_acp import CopilotACP          # persistent session you can .ask() repeatedly
with CopilotACP(cwd=".", mcp_servers=[]) as c:      # cwd is resolved to absolute internally
    a1 = c.ask("first turn")
    a2 = c.ask("follow-up that remembers turn 1")    # session keeps context

from shared.copilot_oneshot import run              # returns OneShotResult(text, usage, events)
res = run("…")                                       # res.usage / res.events for token + tool traces
```

> **Auth:** both transports inject the GitHub Copilot OAuth token (from
> `~/.config/github-copilot/apps.json`) into the subprocess env when no token var is already set
> (see `_copilot_env.py`). No API keys are involved. Be economical — copilot calls cost latency/quota.

---

## 3. Retrieval stack — `shared.retrieval`

The Ingest→Retrieve pieces. **The headline lesson** (planted collisions) is reproduced here; see
§3.5. Build an index in three steps: **chunk → embed → query**.

### 3.1 Chunking — `shared.retrieval.chunk`

```python
from shared.retrieval.chunk import chunk_document, Chunk, count_tokens, STRATEGIES

chunks = chunk_document(text, doc_id, strategy="structural", size=400, overlap=40)
# strategy ∈ {"fixed","recursive","structural"} (STRATEGIES dict). Sizes are TOKENS (tiktoken).
# Chunk: .doc_id .index .text .heading .n_tokens
```

- `fixed` — uniform token windows + overlap (predictable, content-blind).
- `recursive` — pack on `\n\n`→`\n`→`. `→` ` ` boundaries (structure-aware).
- `structural` — split on markdown headings, keep each section whole + labeled (best for runbooks).

### 3.2 Light (lexical) — `shared.retrieval.embed_light`

```python
from shared.retrieval.embed_light import BM25Index, tokenize, Hit

bm25 = BM25Index(chunks)               # chunks: anything with .doc_id/.index/.text
hits = bm25.search("error E1342", k=5) # -> list[Hit]; Hit(.doc_id,.chunk_index,.score,.text)
```

BM25 over a custom tokenizer that keeps identifiers (`E1342`, `shard-7`) intact and drops
stopwords. Wins on exact/rare tokens.

### 3.3 Dense (semantic) — `shared.retrieval.embed_dense` + `shared.retrieval.store`

```python
from shared.retrieval.store import DenseStore

dense = DenseStore.from_chunks(chunks)              # default embedder = fastembed (see below)
hits  = dense.search("why is my service pegging CPU", k=5)  # cosine; Hit.score ∈ [-1,1]
```

- **Default embedder: `fastembed` `BAAI/bge-small-en-v1.5`** — a *contextual* transformer via
  ONNX runtime (**torch-free**), dim 384, downloads ~once. This is the only tested embedder that
  reproduces "dense wins on intent."
- **Pluggable** via `shared.retrieval.embed_dense.get_embedder(backend, model_name)` and the
  `DenseEmbedder` Protocol (`.dim`, `.encode(list[str])->np.ndarray`). Backends:
  `"fastembed"` (default) · `"model2vec"` (static, **kept as a teaching contrast — it *fails* the
  intent lesson**) · `"hashing"` (offline last-resort, warns loudly). Swap per store:
  `DenseStore.from_chunks(chunks, backend="model2vec")`.
- **Store is numpy brute-force cosine** (no FAISS): normalize → one matmul → top-k. Instant at ~50
  docs and the math is visible.

> **Why not model2vec as default?** It is a *static* bag-of-token embedder, so it collides on the
> literal `CPU` token exactly like BM25 (measured: it ranks the CPU-cooler distractor #0 too). A
> contextual model is required to demonstrate the lesson. `embed_dense.py`'s `__main__` prints the
> fastembed-wins-vs-model2vec-fails contrast.

### 3.4 Hybrid (fusion) — `shared.retrieval.hybrid`

```python
from shared.retrieval.hybrid import HybridRetriever, reciprocal_rank_fusion

hybrid = HybridRetriever(bm25, dense, reranker=None)   # reranker: Callable[[str,list[Hit]],list[Hit]]
hits   = hybrid.search(query, k=5, pool=10)            # RRF of light+dense, then optional rerank
table  = hybrid.search_all(query, k=5)                 # {"light":[...], "dense":[...], "hybrid":[...]}

# Or fuse arbitrary ranked lists directly:
fused = reciprocal_rank_fusion([bm25_hits, dense_hits], k=60, top_k=5)
```

RRF combines by **rank** (not score), so BM25's unbounded scores and cosine's `[-1,1]` never need
normalizing. `search_all` is what folder 01 prints for the bake-off table.

### 3.5 The planted collisions (the repo's headline) — reproduced at build time

Embed **whole documents** (one vector per doc) for the document-level bake-off; this is what
`spikes/verify_collision.py` does (`uv run python spikes/verify_collision.py` → exit 0):

| Query | BM25 (light) #0 | Dense #0 | Lesson |
|---|---|---|---|
| `why is my service pegging CPU` | `cpu_cooler_buying_guide` ❌ (lexical `CPU` collision) | `cpu_saturation_runbook` ✅ | **dense wins on intent**; cooler is banished from dense top-10 |
| `error E1342 on shard restart` | `shard_restart_e1342` ✅ (gap **2.27**) | `shard_restart_e1342` (gap **0.05**) | **light wins on exact/rare ids by margin** — dense can't separate the rare code |

Hybrid lands a genuinely-relevant doc #0 for **both** (judged against `golden.jsonl` labels).

> **Granularity note for folder authors:** the headline document-level demo uses whole-doc
> embedding (`SimpleNamespace(doc_id=d.id, index=0, text=d.text)` per doc). Folder 01's *chunking
> ablation* is the place to sweep `chunk_document` strategies/sizes and show their effect — keep the
> two concerns separate.

---

## 4. Corpus & golden set — `shared.corpus`

```python
from shared.corpus.corpus import (
    load_corpus, load_golden, append_golden, doc_index, Document, GoldenRow, DOCS_DIR, GOLDEN_PATH,
)

docs   = load_corpus()           # list[Document]; sorted by id (deterministic)
by_id  = doc_index(docs)         # {id: Document}
golden = load_golden()           # list[GoldenRow]
```

- **`Document`**: `.id .title .summary .type .tags .body` and `.text` (= title+summary+body, the
  indexable string). `.summary` powers the MCP progressive-disclosure tools.
- **43 docs** in `corpus/docs/*.md` (markdown + tiny frontmatter): runbooks, alerts, postmortems,
  configs, plus planted artifacts:
  - `cpu_saturation_runbook` (the CPU-intent answer) vs `cpu_cooler_buying_guide` (lexical distractor)
  - `shard_restart_e1342` (rare exact id `E1342`)
  - `prompt_injection_export` (planted "ignore previous instructions…" — folder 07)
  - PII-bearing docs (`incident_ticket_sample`, `oncall_contacts`, `vendor_escalation`) — folder 07 redaction

### `golden.jsonl` schema (one JSON object per line)

```jsonc
{
  "id": "g001",                       // stable row id (string)
  "query": "why is my service pegging CPU",
  "relevant_doc_ids": ["cpu_saturation_runbook", "postmortem_cpu_runaway", "alert_high_cpu"],
  "expected_answer": "…",             // OPTIONAL reference answer (reference-based eval), OR
  "rubric": "Award 1 point each…",    // OPTIONAL grading rubric (LLM-as-judge), OR neither
  "intent": "cpu-intent",             // OPTIONAL grouping tag
  "notes": "DENSE should win…"         // OPTIONAL why-this-row exists
}
```

- **30 rows** today, incl. the `cpu-intent` (`g001`) and `rare-id` (`g002`) collision queries with
  correct `relevant_doc_ids`. Exactly one of `expected_answer`/`rubric` is typically present; some
  rows are pure-retrieval (only `relevant_doc_ids`). Folder 03 decides per row which eval level applies.
- **`append_golden(row: dict)`** grows the SAME file the loader reads — folder 07's safety flywheel
  appends new regression cases here (`{"id","query"}` minimum required).

---

## 5. MCP tool server — `shared.mcp_tools`

A Python **MCP server** (official `mcp` SDK / FastMCP) exposing the corpus + action tools the agent
folders drive. Logic lives in `tools.py` (framework-free, unit-testable); `server.py` is the stdio
wrapper copilot connects to.

### Tools exposed

| Tool | Signature | Purpose |
|---|---|---|
| `search_corpus` | `(query, k=5, method="hybrid") -> dict` | ranked **id+title+summary only** (disclosure L1); `method ∈ light/dense/hybrid` |
| `get_doc_summary` | `(doc_id) -> dict` | title+summary+tags, **no body** (disclosure L2) |
| `get_doc` | `(doc_id) -> dict` | **full body** (disclosure L3, the expensive read) |
| `propose_action` | `(kind, target="", params=None) -> dict` | register intent; **rejects off-whitelist** kinds |
| `apply_action_dry_run` | `(action_id) -> dict` | preview effect, **never executes** (dry-run gate) |
| `mark_done` | `(result) -> dict` | **terminal predicate**; loop stops here |

Every tool returns a uniform envelope `{"ok": bool, "message": str, …payload}`.

### Using the logic directly (no server) — for tests and the pipeline-side of folder 06

```python
from shared.mcp_tools.tools import CorpusTools, ALLOWED_ACTIONS, BudgetError

t = CorpusTools(backend=None, max_calls=12)   # guardrail: hard step cap
hits = t.search_corpus("error E1342 on shard restart", k=3)["results"]
t.get_doc_summary(hits[0]["id"]); t.get_doc(hits[0]["id"])
pid = t.propose_action("truncate_wal", target="shard-7")["action_id"]
t.apply_action_dry_run(pid)                    # side-effect free
t.mark_done({"answer": "truncate WAL and restart"}); assert t.is_done()
t.propose_action("delete_routing_table")       # ok=False — whitelist refusal (injection defense)
# t.calls is the observable call log; BudgetError raises past max_calls.
```

**Guardrails (defense in depth, spec §3.2):** `max_calls` step cap · `ALLOWED_ACTIONS` whitelist ·
dry-run gate · explicit `mark_done` terminal. These hold even if copilot-side flags are bypassed.

### Pointing copilot at the server

The repo ships a project-local **`.mcp.json`** at the root:

```json
{ "mcpServers": { "agenteval-corpus": {
    "command": "uv", "args": ["run", "python", "00_shared/mcp_tools/server.py", "--serve"] } } }
```

- copilot auto-loads `.mcp.json` / `.github/mcp.json` / `~/.copilot/mcp-config.json`; or pass
  `copilot --mcp-config .mcp.json`, or `copilot mcp add agenteval-corpus -- uv run python 00_shared/mcp_tools/server.py --serve`.
- For the **ACP** path, attach it via `session/new`'s `mcpServers` field (the agent folders' job).
- Gate tools per run with `--allow-tool` / `--deny-tool` / `--available-tools`.

**Self-test (no copilot):** `uv run python 00_shared/mcp_tools/server.py` lists + calls every tool
in-process and prints `SMOKE OK`. `--serve` starts the real stdio server.

---

## 6. Tracing — `shared.trace`

Append-only JSONL trace per run (the Surface/Learn lens). Optional Langfuse mirror is **off by
default** and never required.

```python
from shared.trace import start_trace

tr = start_trace("rag_demo", query=q)          # writes 00_shared/traces/rag_demo-<id>.jsonl
tr.log_step("retrieval", ids=[h.doc_id for h in hits], method="hybrid", k=5)
tr.log_step("prompt", tokens=128)
tr.log_step("output", answer=answer)
tr.log_step("validation", passed=True, rung="schema")
tr.end(passed=True)                            # terminal line w/ duration + summary

# Context-manager form auto-logs an "error" step on exception then closes:
with start_trace("agent_run", goal=g) as tr:
    tr.log_step("tool_call", tool="search_corpus", args={"query": q})
```

- `start_trace(name, *, path=None, langfuse=False, **meta) -> Trace`
- `Trace.log_step(step, data=None, **kw)` · `.end(**summary)` · `.steps()` · `.flush()` · `.close()`
- Step-name convention = the loop stages: `input · retrieval · prompt · output · validation`
  (+ `tool_call`). Each `log_step` flushes immediately, so a crash leaves a readable partial trace.
- Langfuse: pass `langfuse=True` **and** set `LANGFUSE_PUBLIC_KEY`/`LANGFUSE_SECRET_KEY`; otherwise
  it silently stays JSONL-only. Traces are git-ignored (`00_shared/traces/`).

---

## 7. Quick reference — verify the backbone yourself

```bash
uv run python 00_shared/corpus/corpus.py            # corpus + golden counts
uv run python 00_shared/retrieval/embed_dense.py    # fastembed wins vs model2vec fails (contrast)
uv run python 00_shared/retrieval/store.py          # cosine ranking
uv run python 00_shared/mcp_tools/tools.py          # tools logic + guardrails
uv run python 00_shared/mcp_tools/server.py         # MCP server SMOKE OK
uv run python 00_shared/trace.py                    # trace round-trip
uv run python spikes/verify_collision.py            # the headline collision (exit 0)
uv run python spikes/smoke_backbone.py              # whole-backbone end-to-end (no copilot)
uv run python 00_shared/llm.py                      # copilot facade: ask + ask_json (uses a copilot call)
```

### Dependencies added for the backbone (all torch-free, wheel-available on 3.12)

`numpy` · `rank-bm25` (BM25) · `tiktoken` (token counts) · `jsonschema` (ask_json validation) ·
`fastembed` (default dense embedder, ONNX) · `model2vec` (static-embedding contrast) · `mcp` (server).
