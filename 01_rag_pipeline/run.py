"""run.py — the 01_rag_pipeline demo: a fixed Ingest→Retrieve→Reason→Validate pipeline.

Purpose: run the whole folder as one narrated walkthrough. It (1) builds the
retrieval stack, (2) prints the retrieval BAKE-OFF that reproduces the planted
collisions and scores light/dense/hybrid with recall@k & MRR, (3) runs the
CHUNKING ABLATION and names the trade-off, then (4) does a grounded GENERATION
step through copilot and runs a VALIDATION GATE on the answer — all stages
written to a JSONL trace. The demo IS the explanation.

Interview concept: *a RAG pipeline is a fixed, predictable sequence of stages —
Ingest, Retrieve, Reason, Validate — and each stage is evaluated on its own
terms.* This folder is the "default to a pipeline" baseline the later agent
folders are measured against (spec §4, folder 06). It is deterministic by design:
no step decides what to do next, so its cost and behavior are predictable.

Where it sits in the loop: it walks the first four stages end to end and Surfaces
them via the trace; the Learn lens is the metrics it prints.

Maps to spec §1–§4 (the loop, the bake-off, the chunking ablation, gen+gate) and
§5.1 (narrated demo output). Run: `uv run python 01_rag_pipeline/run.py`.
"""

# --- canonical run.py header (API.md §1) ------------------------------------
import importlib
import pathlib
import sys

# Repo root = parent of this folder. Put it on sys.path so `00_shared` imports…
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
importlib.import_module("00_shared")  # …and run its __init__ to register `shared`
# This folder's own modules sit next to run.py; make them importable by name too.
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

# Backbone (via the clean `shared` alias) …
from shared.corpus.corpus import load_corpus, load_golden
from shared.trace import start_trace

# … and this folder's focused modules (each demonstrates one stage).
from ablation import print_ablation
from bakeoff import print_bakeoff
from generate import generate_and_validate
from index import build_stack, whole_doc_chunks

# Keep copilot calls to a couple of REPRESENTATIVE queries — one per collision —
# so the demo stays ~1 min (spec §7 cost/latency). The retrieval/eval stages above
# need no LLM at all; only this step does.
GEN_QUERIES = (
    "why is my service pegging CPU",   # intent query — dense/hybrid should ground it
    "error E1342 on shard restart",    # rare-id query — light/hybrid should ground it
)

# The retrieval cutoff used throughout the run. One constant so the metric key
# (`recall@{K}`) and every call site never drift apart.
K = 3


def _banner(title: str) -> None:
    print("\n" + "#" * 78)
    print(f"# {title}")
    print("#" * 78)


def main() -> int:
    """Run the four-stage pipeline as a narrated walkthrough; return a shell code."""
    _banner("01_rag_pipeline — Ingest → Retrieve → Reason → Validate (a FIXED pipeline)")
    print(
        "A RAG pipeline is four predictable stages. We make each one empirical:\n"
        "  • Ingest    — chunk the docs (granularity is a tuned knob; see the ablation)\n"
        "  • Retrieve  — light vs dense vs hybrid, scored with recall@k & MRR\n"
        "  • Reason    — copilot answers grounded in retrieved context\n"
        "  • Validate  — a gate rejects answers that don't cite a retrieved doc id\n"
        "Why a pipeline (not an agent)? It is deterministic and cheap to evaluate —\n"
        "the baseline you only upgrade to an agent where a step truly needs to decide\n"
        "its own next move (that is folder 06's measured comparison)."
    )

    # --- Ingest source + eval reference (the controlled dataset) ------------
    docs = load_corpus()
    golden = load_golden()
    retrieval_rows = [g for g in golden if g.relevant_doc_ids]
    print(f"\nCorpus: {len(docs)} SRE docs (with planted collisions). "
          f"Golden: {len(golden)} rows ({len(retrieval_rows)} scorable for retrieval).")

    tr = start_trace("rag_pipeline", n_docs=len(docs), n_golden=len(golden))
    tr.log_step("input", n_docs=len(docs), n_golden=len(golden),
                collision_queries=[g.query for g in golden if g.id in ("g001", "g002")])

    # --- Stage 1+2: Ingest (whole-doc) + Retrieve bake-off -----------------
    _banner("STAGE Retrieve — the bake-off (loads the dense embedder once; ~10s)")
    # Whole-doc index: one vector per document, matching the headline lesson's
    # granularity (the chunking ablation studies sub-document splits separately).
    whole_doc_stack = build_stack(whole_doc_chunks(docs))
    bakeoff_summary = print_bakeoff(whole_doc_stack, golden, k=K)
    tr.log_step("retrieval", stage="bakeoff", summary=bakeoff_summary)

    # --- Stage 1 (revisited): the chunking ablation ------------------------
    _banner("STAGE Ingest — the chunking ablation (reuses the same embedder)")
    ablation_rows = print_ablation(docs, golden, k=K)
    recall_key = f"recall@{K}"  # derive the metric key from K so they never drift
    tr.log_step("retrieval", stage="ablation", n_configs=len(ablation_rows),
                best=max(ablation_rows, key=lambda r: r[recall_key]))

    # --- Stage 3+4: Reason (copilot) + Validate (the gate) -----------------
    _banner("STAGE Reason + Validate — grounded generation, then the citation gate")
    print("Two representative queries (one per collision). copilot answers from the\n"
          "retrieved context and MUST cite a retrieved [doc_id]; the gate checks it.\n"
          "If copilot is slow/unavailable, the step degrades — retrieval/eval above\n"
          "never depended on it.\n")
    n_pass = 0
    n_degraded = 0
    for q in GEN_QUERIES:
        result = generate_and_validate(q, whole_doc_stack, k=4, trace=tr)
        verdict = result["verdict"]
        status = "DEGRADED (no LLM)" if result["degraded"] else (
            "PASS" if verdict["passed"] else "FAIL")
        print(f"[{status}] {q!r}")
        if result["answer"]:
            print(f"    answer: {result['answer'].strip()[:240]}")
        print(f"    gate  : passed={verdict['passed']} — {verdict['reason']} "
              f"(cited {verdict['citations'] or '—'})\n")
        n_pass += int(verdict["passed"])
        n_degraded += int(result["degraded"])

    # --- Surface: close the trace + the soundbite --------------------------
    # The run "passed" if nothing crashed; we report gate/degradation counts
    # honestly rather than asserting every generation passed.
    tr.end(passed=True, gen_queries=len(GEN_QUERIES), gen_passed=n_pass,
           gen_degraded=n_degraded,
           best_method=max(bakeoff_summary, key=lambda m: bakeoff_summary[m][recall_key]))
    _banner("Trace + takeaway")
    print(f"Trace written: {tr.path}")
    print(f"Steps logged : {len(tr.steps())}  |  generation gate: {n_pass}/{len(GEN_QUERIES)} passed")
    print(
        "\n金句 (the one-liner):\n"
        '  "Retrieval gives facts, reasoning gives judgment — and lexical '
        "'success' can\n"
        '   still hand reasoning the wrong facts; that is why I separate retrieval\n'
        "   eval (recall@k/MRR) from answer eval.\"\n"
        "\nWhy not jump straight to an agent? An agent buys flexibility by spending\n"
        "predictability, cost, and evaluability. This task's steps are fixed, so the\n"
        "pipeline is the right default — and Datadog runs telemetry/runbook retrieval\n"
        "at a scale where predictable, separately-eval'd stages are the point."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
