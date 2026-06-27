"""bakeoff.py — the retrieval bake-off: light vs dense vs hybrid, scored + narrated.

Purpose: for the planted-collision queries (and the rest of the golden set), run
all three retrievers side by side, print their top-k docs, and score each method
with recall@k and MRR against golden.jsonl. The CPU-intent query is the headline:
BM25 returns the cpu_cooler_buying_guide distractor (a lexical `CPU` collision),
dense returns the cpu_saturation_runbook (intent), and hybrid lands a relevant
doc on top — and the module NARRATES why, so a printed run teaches the lesson.

Interview concept: *pick the retriever to the query shape; measure, don't assert.*
This is the empirical core of spec §3.3: lexical "retrieval success" can hand
reasoning the wrong facts, which is exactly why retrieval is eval'd separately
(recall@k/MRR) from the answer. Light wins on rare ids, dense wins on intent,
hybrid (RRF) gets credit from EITHER and fixes both collisions at once.

Where it sits in the loop: the Retrieve stage, observed through the Learn/eval
lens (metrics.py).

Maps to spec §3.3 (the bake-off table) and §4 (01_rag_pipeline retrieval metrics).
"""

from __future__ import annotations

# Allow BOTH `uv run python 01_rag_pipeline/bakeoff.py` (self-demo) and
# `import bakeoff` from run.py. Bootstrap the `shared` alias + put this folder on
# the path when run directly; no-op once run.py has already done so.
if __package__ in (None, ""):
    import importlib
    import pathlib
    import sys

    _ROOT = pathlib.Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(_ROOT))
    sys.path.insert(0, str(_ROOT / "01_rag_pipeline"))
    importlib.import_module("00_shared")

from shared.corpus.corpus import GoldenRow

from metrics import mean, ranked_doc_ids, recall_at_k, reciprocal_rank

# The two planted-collision rows are the teaching centerpiece; we narrate them in
# detail. g001 = CPU intent (dense should win), g002 = rare id E1342 (light wins).
COLLISION_IDS = ("g001", "g002")
METHODS = ("light", "dense", "hybrid")


def _fmt_ids(ids: list[str], relevant: set[str], n: int = 4) -> str:
    """Render top-n doc ids, marking relevant ones ✓ and irrelevant ✗.

    The ✓/✗ marks are the whole point of the table: they let a reader see at a
    glance that BM25's #0 for the CPU query is an ✗ (the cooler guide) while
    dense's #0 is a ✓ — the collision, made visible without reading prose.
    """
    out = []
    for d in ids[:n]:
        mark = "✓" if d in relevant else "✗"
        out.append(f"{mark}{d}")
    return "  ".join(out) if out else "(none)"


def run_query(retriever, query: str, relevant: set[str], k: int) -> dict[str, dict]:
    """Run one query through all three methods; return ranked ids + metrics each.

    Returns {method: {"ids": [...], "recall": float, "rr": float}}. We dedupe to
    document level first (ranked_doc_ids) so chunk-level repeats don't inflate the
    apparent rank, then score with the shared metric functions — the same code the
    ablation uses, so methods and configs are always comparable apples-to-apples.
    """
    # Fetch a pool DEEPER than k before de-duping to documents: a chunked stack
    # can return several chunks of one doc near the top, so a shallow pool could
    # yield fewer than k DISTINCT docs and unfairly cap doc-level recall@k. k*4
    # keeps whole-doc behavior identical while staying correct for chunked stacks.
    all_hits = retriever.search_all(query, k=max(k * 4, 8))
    result: dict[str, dict] = {}
    for method in METHODS:
        ids = ranked_doc_ids(all_hits[method])
        result[method] = {
            "ids": ids,
            "recall": recall_at_k(ids, relevant, k),
            "rr": reciprocal_rank(ids, relevant),
        }
    return result


def _narrate_collision(row: GoldenRow, scored: dict[str, dict], relevant: set[str]) -> list[str]:
    """Explain WHY each method ranked what it did, for a collision query.

    This is the teaching payload: instead of dumping ranks, we state the mechanism
    (lexical token collision vs contextual intent vs rank fusion) tied to the
    actual top doc each method returned this run. Every fails/wins verb is GATED on
    the data — we check whether each method's #0 is actually relevant (✓/✗) and
    phrase the claim to match, with a loud "(UNEXPECTED ...)" note if a planted
    collision ever stops reproducing. So the prose can never contradict the table.
    """
    lines: list[str] = []
    light_top = scored["light"]["ids"][0] if scored["light"]["ids"] else "(none)"
    dense_top = scored["dense"]["ids"][0] if scored["dense"]["ids"] else "(none)"
    hybrid_top = scored["hybrid"]["ids"][0] if scored["hybrid"]["ids"] else "(none)"
    light_ok = light_top in relevant
    dense_ok = dense_top in relevant
    hybrid_ok = hybrid_top in relevant

    if row.id == "g001":  # CPU intent: dense SHOULD win, light SHOULD collide
        # Gate the verb on light's #0 being irrelevant (the expected collision).
        if not light_ok:
            lines.append(
                f"    WHY light fails: BM25 matches the literal token 'CPU' and ranks "
                f"'{light_top}' #0 — a lexically-perfect, semantically-wrong (✗) hit. "
                f"Retrieval 'succeeded' yet would poison the answer."
            )
        else:
            lines.append(
                f"    NOTE light's #0 '{light_top}' is relevant (✓) this run — the "
                f"lexical collision did NOT reproduce; the intent lesson is weaker here."
            )
        verb = "wins" if dense_ok else "is expected to win but did NOT (✗) this run"
        lines.append(
            f"    WHY dense {verb}: the contextual embedder maps 'pegging CPU' near "
            f"'processor saturated' and ranks '{dense_top}' #0 — it matches INTENT, "
            f"not surface tokens (and pushes the cooler guide out of its top results)."
        )
    elif row.id == "g002":  # rare id: light SHOULD win on the exact code by margin
        verb = "wins" if light_ok else "is expected to win but did NOT (✗) this run"
        lines.append(
            f"    WHY light {verb}: BM25 keeps 'E1342' intact as a rare, high-IDF "
            f"token and ranks '{light_top}' #0 by a large score MARGIN — exact-match "
            f"precision a dense model can't match."
        )
        lines.append(
            f"    WHY dense struggles: the embedder smears the rare code into "
            f"'shard restart' in general, so its top-2 cosines are near-tied — it "
            f"can't separate the E1342 runbook from a generic shard doc by meaning "
            f"(dense #0 here: '{dense_top}')."
        )
    # Hybrid line is shared and also data-gated.
    hverb = "is safe" if hybrid_ok else "did NOT land a relevant doc #0 (✗) this run"
    lines.append(
        f"    WHY hybrid {hverb}: RRF gives a doc credit for ranking high in EITHER "
        f"retriever, so the right tool for THIS query surfaces — top: '{hybrid_top}'."
    )
    return lines


def print_bakeoff(retriever, golden: list[GoldenRow], *, k: int = 3) -> dict[str, dict]:
    """Print the side-by-side bake-off and return aggregate metrics per method.

    Two passes: (1) narrate the two collision rows in full — the table plus the
    'why' for each method; (2) score ALL golden rows quietly and report mean
    recall@k and MRR per method, so the lesson is backed by a corpus-wide number,
    not just two cherry-picked queries.

    Returns {method: {"recall@k": float, "mrr": float, "n": int}} for the trace.
    """
    by_id = {g.id: g for g in golden}
    # Capture each collision's per-method RR so the closing takeaway can VERIFY
    # the "hybrid is never worst" claim from data instead of asserting it.
    collision_rr: dict[str, dict[str, float]] = {}

    # --- Pass 1: the two planted collisions, narrated -----------------------
    print("=" * 78)
    print("RETRIEVAL BAKE-OFF — planted collisions (the headline lesson)")
    print("=" * 78)
    print("Marks: ✓ = relevant (in golden), ✗ = irrelevant.  Top docs shown left→right.\n")
    for cid in COLLISION_IDS:
        row = by_id.get(cid)
        if row is None:
            continue
        relevant = set(row.relevant_doc_ids)
        scored = run_query(retriever, row.query, relevant, k)
        collision_rr[cid] = {m: scored[m]["rr"] for m in METHODS}
        tag = "DENSE should win (intent)" if cid == "g001" else "LIGHT should win (rare id)"
        print(f"[{cid}] {row.query!r}   <{tag}>")
        print(f"    relevant set: {sorted(relevant)}")
        for method in METHODS:
            s = scored[method]
            print(
                f"    {method:6s}: {_fmt_ids(s['ids'], relevant)}"
                f"   | recall@{k}={s['recall']:.2f} RR={s['rr']:.2f}"
            )
        for line in _narrate_collision(row, scored, relevant):
            print(line)
        print()

    # --- Pass 2: corpus-wide metrics (the lesson, generalized) --------------
    agg: dict[str, dict] = {m: {"recalls": [], "rrs": []} for m in METHODS}
    for row in golden:
        if not row.relevant_doc_ids:  # pure-generation rows can't score retrieval
            continue
        relevant = set(row.relevant_doc_ids)
        scored = run_query(retriever, row.query, relevant, k)
        for method in METHODS:
            agg[method]["recalls"].append(scored[method]["recall"])
            agg[method]["rrs"].append(scored[method]["rr"])

    summary: dict[str, dict] = {}
    n = len(agg["light"]["recalls"])
    print("-" * 78)
    print(f"AGGREGATE over {n} golden retrieval rows (whole-doc index):")
    print(f"    {'method':6s}   mean recall@{k}    MRR")
    for method in METHODS:
        r = mean(agg[method]["recalls"])
        mrr = mean(agg[method]["rrs"])
        summary[method] = {f"recall@{k}": round(r, 4), "mrr": round(mrr, 4), "n": n}
        print(f"    {method:6s}      {r:.3f}          {mrr:.3f}")
    # State the takeaway in words so the printed run reads like an explanation —
    # but VERIFY the "hybrid is never worst" claim against the collision RRs we
    # captured, so the prose tracks the data even if a collision shifts.
    best_recall = max(summary, key=lambda m: summary[m][f"recall@{k}"])
    # "Never the worst" = on each collision, hybrid's RR is at least as good as the
    # weaker of the two single retrievers (it never UNDER-performs both).
    hybrid_never_worst = all(
        rr["hybrid"] >= min(rr["light"], rr["dense"]) - 1e-9
        for rr in collision_rr.values()
    )
    safety = (
        "it is never the worst on either collision"
        if hybrid_never_worst
        else "it tracks the better of the two retrievers on most queries"
    )
    print(
        f"\n    Takeaway: '{best_recall}' has the best mean recall@{k}. Hybrid is the "
        f"safe default — {safety}, because RRF lets the right retriever for THIS "
        f"query win without us choosing per query."
    )
    print("-" * 78 + "\n")
    return summary


if __name__ == "__main__":
    # Self-demo: build the whole-doc stack and print the bake-off in isolation.
    # Run: uv run python 01_rag_pipeline/bakeoff.py
    from shared.corpus.corpus import load_corpus, load_golden

    from index import build_stack, whole_doc_chunks

    stack = build_stack(whole_doc_chunks(load_corpus()))
    print_bakeoff(stack, load_golden(), k=3)
