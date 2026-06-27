"""ablation.py — chunking ablation: sweep strategy × size, measure retrieval recall.

Purpose: hold the retrievers fixed and vary ONLY the Ingest granularity — chunk
strategy ∈ {fixed, recursive, structural} across small/large sizes — to show
empirically how chunking moves retrieval recall. It prints a compact table and
names the trade-off the numbers actually demonstrate: over-splitting fragments a
section away from its context (here it COSTS recall), while large chunks stay
coherent but dilute the query signal and cost more tokens — and there is no
universal winner, because the sweet spot tracks document length.

Interview concept: *chunking is a retrieval-quality knob, not a detail — and you
must MEASURE it, not assume it.* The same corpus and retrievers score differently
depending on where we draw boundaries, so "how do you chunk?" is a real design
question with a corpus-specific answer (spec §3.3 / §4). A nice second-order
lesson lives here too: retrieval recall and answer faithfulness are different
axes — a chunking that doesn't move recall can still change how much context each
citation carries — which is why we eval them separately.

Where it sits in the loop: the Ingest step, scored through the Retrieve + Learn
lens. Deliberately separate from the bake-off (which fixes chunking and varies
retrievers) so each ablation isolates one variable.

Maps to spec §4 (01_rag_pipeline chunking ablation) and notes "chunking trade-offs".
"""

from __future__ import annotations

# Allow BOTH `uv run python 01_rag_pipeline/ablation.py` (self-demo) and
# `import ablation` from run.py. Bootstrap the `shared` alias + put this folder on
# the path when run directly; no-op once run.py has already done so.
if __package__ in (None, ""):
    import importlib
    import pathlib
    import sys

    _ROOT = pathlib.Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(_ROOT))
    sys.path.insert(0, str(_ROOT / "01_rag_pipeline"))
    importlib.import_module("00_shared")

from shared.corpus.corpus import Document, GoldenRow

from index import build_stack, chunk_corpus, get_shared_embedder
from metrics import mean, ranked_doc_ids, recall_at_k, reciprocal_rank

# The sweep grid. Kept small (one screen, ~1-min budget) but spanning both axes
# that matter: strategy (fixed/recursive/structural) AND size (small vs large
# within a strategy). Sizes are chosen against the corpus shape — docs are short
# (median ~110 tokens), so these sizes produce genuinely different chunkings
# rather than collapsing to "one chunk per doc".
# (strategy, size_tokens, overlap_tokens)
SWEEP: tuple[tuple[str, int, int], ...] = (
    ("fixed", 64, 8),          # tiny uniform windows — most fragmented
    ("fixed", 256, 32),        # large uniform windows — size contrast within 'fixed'
    ("recursive", 128, 16),    # medium, structure-aware packing
    ("recursive", 256, 32),    # large, structure-aware — size contrast within 'recursive'
    ("structural", 256, 32),   # heading-aware — splits each runbook into its sections
)

# Chunk pool fetched BEFORE de-duping to documents. WHY deeper than k: a fine
# chunking puts several chunks of the same doc near the top, so fetching only k
# chunks could yield fewer than k DISTINCT docs and unfairly cap doc-level
# recall@k. Pulling a deeper pool first makes the strategies comparable on the
# document-level metric regardless of how many chunks each produces.
READ_POOL = 12


def _score_config(
    docs: list[Document], golden: list[GoldenRow], *, strategy: str, size: int, overlap: int, k: int
) -> dict:
    """Chunk the corpus one way, build the stack, score hybrid recall@k / MRR.

    We score the HYBRID retriever because it is the production default and isolates
    the chunking effect from the light-vs-dense question the bake-off already
    covered. Returns the config's mean recall@k, MRR, and chunk-count (the cost
    proxy: more/finer chunks = more vectors to store and read).
    """
    chunks = chunk_corpus(docs, strategy=strategy, size=size, overlap=overlap)
    # Reuse the one shared embedder — this is what keeps a 5-cell sweep fast.
    stack = build_stack(chunks, embedder=get_shared_embedder())

    recalls, rrs = [], []
    for row in golden:
        if not row.relevant_doc_ids:
            continue
        relevant = set(row.relevant_doc_ids)
        # Fetch a deeper chunk pool, THEN dedupe to docs (see READ_POOL) so a
        # fine chunking isn't penalized by same-doc chunks crowding the top-k.
        ids = ranked_doc_ids(stack.search(row.query, k=READ_POOL))
        recalls.append(recall_at_k(ids, relevant, k))
        rrs.append(reciprocal_rank(ids, relevant))

    # Average chunk size in tokens — the dilution/cost half of the trade-off.
    avg_tokens = mean([c.n_tokens for c in chunks])
    return {
        "strategy": strategy,
        "size": size,
        "overlap": overlap,
        "n_chunks": len(chunks),
        "avg_tokens": round(avg_tokens, 1),
        f"recall@{k}": round(mean(recalls), 4),
        "mrr": round(mean(rrs), 4),
    }


def print_ablation(docs: list[Document], golden: list[GoldenRow], *, k: int = 3) -> list[dict]:
    """Run the sweep, print the table, and name the trade-off. Returns the rows.

    The printed table is the artifact; the closing narration converts the numbers
    into the interview soundbite (small=fragmented, large=dilute) so a printed run
    teaches the trade-off rather than just tabulating it.
    """
    print("=" * 78)
    print("CHUNKING ABLATION — vary Ingest granularity, measure Retrieve recall")
    print("=" * 78)
    print("Retriever fixed to HYBRID; only the chunking changes per row.\n")
    print(f"    {'strategy':11s} {'size':>4s} {'ovlp':>4s} {'#chunks':>7s} "
          f"{'avg_tok':>7s}  recall@{k}   MRR")

    rows = []
    for strategy, size, overlap in SWEEP:
        r = _score_config(docs, golden, strategy=strategy, size=size, overlap=overlap, k=k)
        rows.append(r)
        print(f"    {r['strategy']:11s} {r['size']:>4d} {r['overlap']:>4d} "
              f"{r['n_chunks']:>7d} {r['avg_tokens']:>7.1f}  "
              f"{r[f'recall@{k}']:>7.3f}  {r['mrr']:.3f}")

    # Data-driven narration: read the actual best/worst from THIS run so the
    # printed lesson can never contradict the printed numbers. (An earlier draft
    # hardcoded "structural wins" — the measurement disproved it; the honest
    # lesson below is the more interview-worthy one.)
    best = max(rows, key=lambda x: x[f"recall@{k}"])
    worst = min(rows, key=lambda x: x[f"recall@{k}"])
    smallest = min(rows, key=lambda x: x["avg_tokens"])
    largest = max(rows, key=lambda x: x["avg_tokens"])
    # Gate the "fragmentation costs recall" claim on whether the finest chunking is
    # actually the recall loser this run, so the prose matches the table.
    frag_hurts = smallest[f"recall@{k}"] < best[f"recall@{k}"] - 1e-9
    small_clause = (
        "here it COSTS recall (at/near the worst row)"
        if frag_hurts
        else "here it held recall but multiplied chunk count + token cost"
    )
    print()
    print(f"    Best recall@{k}: {best['strategy']} size={best['size']} "
          f"({best[f'recall@{k}']:.3f}).  "
          f"Worst: {worst['strategy']} size={worst['size']} "
          f"({worst[f'recall@{k}']:.3f}).")
    print(
        "    The trade-off, named:\n"
        f"      • SMALL/over-split chunks (e.g. {smallest['strategy']} ~"
        f"{smallest['avg_tokens']:.0f} tok over {smallest['n_chunks']} chunks):\n"
        "        each fragment loses the surrounding section context, so a relevant\n"
        f"        doc matches more weakly and ranks lower — {small_clause}.\n"
        f"      • LARGE chunks (e.g. {largest['strategy']} ~"
        f"{largest['avg_tokens']:.0f} tok over {largest['n_chunks']} chunks):\n"
        "        coherent sections and fewer vectors, but the query signal is diluted\n"
        "        across more text and every retrieved chunk costs more tokens.\n"
        "      • No universal winner: the sweet spot tracks DOC LENGTH. Our docs are\n"
        "        short (median ~110 tok), so a medium chunk ≈ a whole section and\n"
        f"        scores best ({best['strategy']} {best['size']}t); finer splits just\n"
        "        fragment the signal here.\n"
        "    Note the two AXES differ: this measures retrieval RECALL. Bigger chunks\n"
        "    can still raise answer FAITHFULNESS (more context per cite) even when\n"
        "    recall is flat — which is why retrieval eval and answer eval stay\n"
        "    separate (the §3.3 lesson, generalized to chunking)."
    )
    print("=" * 78 + "\n")
    return rows


if __name__ == "__main__":
    # Self-demo: run the chunking sweep in isolation.
    # Run: uv run python 01_rag_pipeline/ablation.py
    from shared.corpus.corpus import load_corpus, load_golden

    print_ablation(load_corpus(), load_golden(), k=3)
