# 01 · RAG Pipeline — the fixed `Ingest → Retrieve → Reason → Validate` loop

> **The interview script for this folder.** It is both a runnable demo and the
> talking-points sheet: run it to *see* the lesson, read it to *say* the lesson.

```bash
uv run python 01_rag_pipeline/run.py        # ~15–20s, no API keys (copilot is the LLM)
```

---

## The framework (say this first)

A RAG system is **not** an agent — it is a **fixed, predictable pipeline of four
stages**, and the senior move is to evaluate each stage *on its own terms*:

| Stage | What it does here | How it's evaluated |
|---|---|---|
| **Ingest** | chunk the 43 SRE docs (granularity is a tuned knob) | the chunking **ablation** → retrieval recall |
| **Retrieve** | BM25 (light) · dense (fastembed) · hybrid (RRF) | the **bake-off** → recall@k / MRR |
| **Reason** | copilot answers grounded in retrieved context | answer is produced, then gated |
| **Validate** | a gate rejects answers with no grounded citation | schema/format check (a pure function) |

The whole run writes a JSONL **trace** (`00_shared/traces/`) — the Surface/Learn
lens — so every stage is auditable after the fact.

---

## Artifact 1 — the retrieval bake-off (the headline)

Two queries with **planted collisions** make the lesson symmetric:

- **`"why is my service pegging CPU"`** — BM25 matches the literal token `CPU` and
  ranks the **CPU-cooler buying guide** #0: a *lexically-perfect, semantically-wrong*
  hit. Retrieval "succeeded" and would hand reasoning a doc about *shopping for fans*.
  The contextual dense embedder maps "pegging CPU" near "processor saturated" and
  ranks the **saturation runbook** #0 — it matches **intent**, not surface tokens.
- **`"error E1342 on shard restart"`** — the dense embedder smears the rare code
  into "shard restart" in general (its top-2 cosines are near-tied); **BM25 keeps
  `E1342` intact** as a rare, high-IDF token and nails the exact-code runbook #0 by
  a large margin. **Light wins on rare identifiers.**

**Hybrid (reciprocal-rank fusion) is the safe default**: it gives a doc credit for
ranking high in *either* retriever, so the right tool for *this* query surfaces —
without us choosing per query. Measured over the golden set: hybrid ties dense on
the best mean recall@3 *and* leads on MRR (it ranks the right doc earliest).

> **Why recall@k AND MRR, not one number?** recall@k asks *did we find the
> relevant docs in the top-k?* (coverage — a missed doc is unrecoverable). MRR
> asks *did we rank the first relevant doc high?* (1.0 at rank 1, 0.5 at rank 2) —
> which is what matters when generation only reads the top one or two chunks.

---

## Artifact 2 — the chunking ablation (the trade-off)

Hold the retriever fixed (hybrid), vary **only** the Ingest granularity:

- **Small / over-split chunks** → each fragment loses the section context that made
  it findable, so a relevant doc matches more weakly and ranks lower. On this corpus
  the finest split (heading-aware `structural`, ~37 tok/chunk) is the **worst** for
  recall — fragmentation *costs* recall, it doesn't help it.
- **Large chunks** → coherent sections and fewer vectors, but the query signal is
  diluted across more text and every retrieved chunk costs more tokens downstream.
- **No universal winner** — the sweet spot tracks **document length**. Our docs are
  short (median ~110 tok), so a *medium* chunk ≈ a whole section and scores best.

> Retrieval **recall** and answer **faithfulness** are *different axes*: a chunking
> that doesn't move recall can still change how much context each citation carries.
> That is the same "separate retrieval eval from answer eval" lesson, generalized.

---

## Artifact 3 — generation + the validation gate

For two representative queries, copilot answers **only from retrieved context** and
**must cite a `[doc_id]`**. The **gate** (`generate.validate_answer`, a pure
function — no LLM) then checks, cheapest-first:

1. answer is non-empty,
2. it contains a `[doc_id]` citation,
3. every cited id was **actually retrieved** (grounded provenance — catches a model
   citing a doc we never surfaced, i.e. fabricated provenance).

If copilot is slow or unavailable the step **degrades gracefully** (verdict =
`DEGRADED`) — the retrieval and eval stages above never depend on the LLM at all.

---

## 金句 (the one-liner to land)

> **"Retrieval gives facts, reasoning gives judgment — and lexical 'success' can
> still hand reasoning the *wrong* facts; that's why I separate retrieval eval
> (recall@k / MRR) from answer eval."**

## Why not the alternative? (the "why not an agent" line)

> **"An agent buys flexibility by spending predictability, cost, and evaluability.
> This task's steps are fixed and independently measurable, so a pipeline is the
> right default — I'd only upgrade the one step that genuinely needs to decide its
> own next move."** (That upgrade, measured, is folder 06.)

Two more "why not" beats, if pushed:
- **Why not dense-only?** It loses on rare identifiers (`E1342`) — the exact tokens
  SRE search lives on. **Why not BM25-only?** It loses on intent and returns
  confident garbage. Hybrid removes the per-query choice.
- **Why not FAISS / a hosted vector DB?** At ~50 docs a numpy brute-force cosine is
  instant and the math is *visible*. Scale is a later problem; clarity isn't.

---

## Tie to Datadog

This is **runbook / telemetry retrieval at scale**: an on-call engineer types a
symptom ("p99 spiked, CPU looks fine") and needs the *right* runbook, not a
lexical look-alike. The CPU collision is the production failure in miniature —
retrieval that *returns a document* while the context is semantically unrelated,
so the downstream summary/alert is confidently wrong. Separating retrieval metrics
from answer metrics, and defaulting to hybrid, is how you keep that honest at the
volume of an observability platform.

---

## Files in this folder (each is a standalone study unit)

| File | Stage | Run it alone |
|---|---|---|
| `metrics.py` | recall@k / MRR (pure) | `uv run python 01_rag_pipeline/metrics.py` |
| `index.py` | build BM25+dense+hybrid; shared embedder | `uv run python 01_rag_pipeline/index.py` |
| `bakeoff.py` | light vs dense vs hybrid, scored + narrated | `uv run python 01_rag_pipeline/bakeoff.py` |
| `ablation.py` | chunking sweep → recall | `uv run python 01_rag_pipeline/ablation.py` |
| `generate.py` | Reason (copilot) + Validate (gate) | `uv run python 01_rag_pipeline/generate.py` *(gate self-test, no LLM)* |
| `run.py` | the full narrated walkthrough | `uv run python 01_rag_pipeline/run.py` |

See `notes-map.md` for the mapping to interview-note topics.
