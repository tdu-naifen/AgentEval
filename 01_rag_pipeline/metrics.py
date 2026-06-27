"""metrics.py — retrieval-quality metrics: recall@k and MRR (pure, no I/O).

Purpose: score a ranked list of retrieved doc ids against a ground-truth set of
relevant doc ids, with the two metrics that matter for retrieval — recall@k
(did we FIND the right docs?) and reciprocal rank / MRR (did we rank them HIGH?).
These functions are deliberately pure: lists and sets in, floats out, no model
and no corpus, so they are trivially testable and reusable by folder 03's eval.

Interview concept: *retrieval eval is separate from answer eval.* Before you can
trust a RAG answer you must measure whether retrieval even handed reasoning the
right facts. recall@k and MRR are the task-verifiable retrieval metrics (spec
§5/§3.3): recall@k cares about coverage in the top-k, MRR cares about how early
the first relevant doc appears — the two capture different failure modes, so we
report both rather than collapsing to one number.

Where it sits in the loop: the Learn/eval lens applied to the Retrieve stage.
It is what makes "hybrid fixes the collision" a measurement, not an assertion.

Maps to spec §4 (01_rag_pipeline retrieval metrics) and notes "retrieval metrics
recall@k / MRR".
"""

from __future__ import annotations

from typing import Iterable


def ranked_doc_ids(hits: Iterable) -> list[str]:
    """Collapse a ranked list of chunk Hits into ranked, de-duplicated doc ids.

    WHY this exists: once we chunk a document into several pieces, retrieval
    returns chunk-level hits and the SAME doc can appear multiple times in the
    top results. For a document-level metric we want each doc counted once, at
    its best (earliest) rank — so we keep first occurrence and drop the rest.
    This is the single seam that lets the whole-doc bake-off and the chunked
    ablation be scored by the exact same metric code.
    """
    seen: set[str] = set()
    out: list[str] = []
    for h in hits:
        if h.doc_id not in seen:
            seen.add(h.doc_id)
            out.append(h.doc_id)
    return out


def recall_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int) -> float:
    """Fraction of the relevant docs that appear in the top-`k` retrieved.

    recall@k = |relevant ∩ top-k| / |relevant|. WHY recall (not precision) is the
    headline retrieval metric for RAG: a missed relevant doc is unrecoverable —
    reasoning can only work with what retrieval surfaced — whereas an extra
    irrelevant doc in the context is comparatively cheap. The trade-off this makes
    visible: pushing k up always helps recall but dilutes the context the model
    must read, so k is a cost/quality dial, not a free win.

    Returns 0.0 for an empty relevant set (nothing to find ⇒ no credit), which
    keeps mean() over many rows well-defined. CALLER CONTRACT: rows with no
    relevant docs are pure-generation rows that can't score retrieval — callers
    (bakeoff/ablation, and folder 03) must SKIP them before averaging, or a 0.0
    will silently deflate the mean. Both callers in this folder skip them.
    """
    if not relevant_ids:
        return 0.0
    topk = set(retrieved_ids[:k])
    found = sum(1 for r in relevant_ids if r in topk)
    return found / len(relevant_ids)


def reciprocal_rank(retrieved_ids: list[str], relevant_ids: set[str]) -> float:
    """1 / (rank of the first relevant doc), or 0.0 if none is retrieved.

    WHY reciprocal rank complements recall@k: recall@k treats rank 1 and rank k
    as equally good as long as the doc is in the window, but for a generation
    step that only reads the top one or two chunks, ranking the right doc FIRST
    matters enormously. RR rewards exactly that — it is 1.0 at rank 1, 0.5 at
    rank 2, 0.2 at rank 5 — so a method that buries the right doc is penalized
    even when its recall looks fine. Mean over queries gives MRR.
    """
    for i, doc in enumerate(retrieved_ids, start=1):  # 1-based: first hit ⇒ RR=1.0
        if doc in relevant_ids:
            return 1.0 / i
    return 0.0


def mean(values: Iterable[float]) -> float:
    """Arithmetic mean with an empty-safe guard (used for mean recall and MRR)."""
    vals = list(values)
    return sum(vals) / len(vals) if vals else 0.0


if __name__ == "__main__":
    # Self-demo: tiny hand-checked cases so the metric definitions are unambiguous.
    # Run: uv run python 01_rag_pipeline/metrics.py
    from types import SimpleNamespace as H

    hits = [H(doc_id="a"), H(doc_id="a"), H(doc_id="b"), H(doc_id="c")]
    assert ranked_doc_ids(hits) == ["a", "b", "c"], "dedupe keeps first rank"

    retrieved = ["x", "b", "a"]  # a,b relevant; b is rank 2, a is rank 3
    relevant = {"a", "b"}
    print("recall@1 =", recall_at_k(retrieved, relevant, 1))  # b not in top-1 (x) ⇒ 0/2 = 0.0
    print("recall@2 =", recall_at_k(retrieved, relevant, 2))  # {x,b} ⇒ 1/2 = 0.5
    print("recall@3 =", recall_at_k(retrieved, relevant, 3))  # {x,b,a} ⇒ 2/2 = 1.0
    print("RR       =", reciprocal_rank(retrieved, relevant))  # first relevant (b) at rank 2 ⇒ 0.5
    assert recall_at_k(retrieved, relevant, 2) == 0.5
    assert reciprocal_rank(retrieved, relevant) == 0.5
    print("MRR(two rows) =", mean([reciprocal_rank(retrieved, relevant), 1.0]))  # (0.5+1.0)/2
    print("metrics self-test OK")
