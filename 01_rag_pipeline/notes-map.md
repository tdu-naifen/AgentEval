# `01_rag_pipeline` → interview-note topic map

How this folder's code maps to the interview-note sections it is meant to cover.
Use it to jump from a note topic to the exact file/function that demonstrates it.

---

## §2 — The six-stage loop (`Ingest → Retrieve → Reason → Validate → Surface → Learn`)

This folder is the **canonical walk of the first four stages** as a *fixed
pipeline* (the deterministic baseline the agent folders are later measured against).

| Loop stage | Where it lives | Note |
|---|---|---|
| **Ingest** | `index.chunk_corpus` / `index.whole_doc_chunks`, `shared.retrieval.chunk` | granularity is a tuned knob, not a default |
| **Retrieve** | `index.build_stack` (BM25 + dense + hybrid), `bakeoff.py` | pick the engine to the query shape |
| **Reason** | `generate.generate_and_validate` → `shared.llm.ask` | answer grounded in retrieved context |
| **Validate** | `generate.validate_answer` (pure gate) | never trust raw model text |
| **Surface / Learn** | `shared.trace` (written by `run.py`), `metrics.py` | the run is auditable; metrics are the learn signal |

**Talking point:** the loop is *fixed and predictable* here — no stage decides what
to do next. That is exactly why it is cheap to evaluate, and the reason to default
to a pipeline before reaching for an agent (cross-ref folder 06).

---

## Information Extraction (retrieve the right facts before reasoning)

- **Core demonstration:** `bakeoff.py` — the planted-collision queries show that
  *retrieval returning a document is not the same as retrieving the right context*.
  BM25 "succeeds" on `"pegging CPU"` by matching the token `CPU` in a cooler-buying
  guide — a textbook Information-Extraction failure that silently poisons the
  downstream reason step.
- **The fix as a design pattern:** `index.build_stack` + `shared.retrieval.hybrid`
  (RRF) — fuse lexical and semantic so a fact strong in *either* signal surfaces.
- **Grounding/provenance:** `generate.build_prompt` injects the doc ids into context
  and `generate.validate_answer` requires the answer to cite a *retrieved* id — the
  extraction must be traceable back to its source.

---

## Retrieval metrics — recall@k and MRR

- **Definitions (pure, hand-checked):** `metrics.recall_at_k`, `metrics.reciprocal_rank`
  (1-based rank), `metrics.mean` (→ MRR). `metrics.ranked_doc_ids` dedupes chunk-level
  hits to document level *before* scoring — the subtle step that makes whole-doc and
  chunked indexes comparable.
- **Applied:** `bakeoff.print_bakeoff` scores light/dense/hybrid per query and in
  aggregate over the golden set; `ablation._score_config` reuses the *same* metric
  code so configs are comparable apples-to-apples.
- **Talking points:**
  - **recall@k** = coverage (a missed relevant doc is unrecoverable) → why it's the
    headline RAG retrieval metric.
  - **MRR** = how *early* the first relevant doc ranks → why it matters when
    generation reads only the top one or two chunks.
  - Report **both**: a method can have fine recall but bury the right doc (low MRR).
  - **Caller contract:** rows without `relevant_doc_ids` are pure-generation rows and
    are *skipped* before averaging (documented in `metrics.recall_at_k`) — otherwise a
    0.0 silently deflates the mean.

---

## Chunking trade-offs

- **Demonstration:** `ablation.py` sweeps `chunk_document` strategy ∈
  {fixed, recursive, structural} × small/large sizes and prints recall@k + MRR +
  chunk-count + avg-tokens per config.
- **The trade-off, named (and measured, not asserted):**
  - **small / over-split** → precise tokens but a section is cut from its context →
    on this short-doc corpus it *costs* recall (fragmentation).
  - **large** → coherent sections, fewer vectors, but diluted signal + higher token
    cost per retrieved chunk.
  - **no universal winner** → the sweet spot tracks **document length**.
- **Second-order point:** retrieval **recall** ≠ answer **faithfulness** — different
  axes, evaluated separately (the same separation the bake-off makes for light vs
  dense). The ablation narration states this explicitly.
- **Design honesty note:** the ablation's printed conclusion is computed from the
  actual run (best/worst/smallest read from the table), so the narration can never
  contradict the numbers — an early hardcoded "structural wins" claim was disproven
  by the measurement and removed.

---

## Validation as a gate (preview of folder 05)

- `generate.validate_answer` is the **bottom rung** of the validation ladder:
  schema/format + grounded-citation, *pure and deterministic* (a gate you can't run
  reproducibly isn't a gate). Costlier rungs — semantic faithfulness, LLM-judge,
  human — are folders 03 and 05. Cross-ref: `shared.llm.ask_json` applies the same
  "validate → repair → retry" idea to the model's *own* JSON output.

---

## Cross-references

- **§3.3 retrieval lesson** is reproduced at build time in `spikes/verify_collision.py`;
  this folder turns that spike into a scored, narrated artifact.
- **Folder 03** reuses `golden.jsonl` and the recall@k/MRR idea for the full eval
  hierarchy; the `metrics.py` skip-contract note is written with that reuse in mind.
- **Folder 06** measures the *pipeline vs agent* trade-off this folder asserts.
