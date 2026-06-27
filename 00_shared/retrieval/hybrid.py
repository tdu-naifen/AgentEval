"""hybrid.py — reciprocal-rank fusion of light + dense, with a rerank hook.

Purpose: combine the BM25 (light) and cosine (dense) retrievers so a query is
served well whether it hinges on an exact identifier OR on intent. Reciprocal
Rank Fusion (RRF) merges the two ranked lists using only RANK, sidestepping the
fact that BM25 scores and cosine similarities live on incomparable scales.

Interview concept: *hybrid retrieval is the punchline of the §3.3 lesson.* Light
wins on rare identifiers, dense wins on intent; each fails on the other. RRF
gives a document credit for ranking highly in EITHER retriever, so the document
strong in the right retriever for *this* query surfaces — fixing both planted
collisions at once. An optional rerank hook models the "then rerank the fused
top-k" production pattern without pulling in a cross-encoder (torch-free repo).

Where it sits in the loop: the Retrieve stage's combiner, sitting above
embed_light.BM25Index and store.DenseStore.

Maps to spec §3.3 (hybrid + rerank wins both) and §4 (01_rag_pipeline bake-off).
"""

from __future__ import annotations

# Allow direct execution (`uv run python .../hybrid.py`) for the self-demo AND
# normal package import. Direct exec has no parent package, so we bootstrap the
# `shared` alias once before the relative import. No-op when imported normally.
if __package__ in (None, ""):
    import importlib
    import pathlib
    import sys

    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
    importlib.import_module("00_shared")
    __package__ = "shared.retrieval"

from collections import defaultdict
from typing import Callable

from .embed_light import Hit

# A reranker takes (query, fused_hits) and returns a reordered list. Kept as a
# plug so folder 01 can drop in an LLM-judge rerank without changing this file.
Reranker = Callable[[str, list[Hit]], list[Hit]]


def reciprocal_rank_fusion(
    ranked_lists: list[list[Hit]], *, k: int = 60, top_k: int = 5
) -> list[Hit]:
    """Fuse multiple ranked Hit lists into one by RRF.

    RRF score for a document = sum over lists of 1/(k + rank), where rank is
    0-based position in that list. WHY this formula:
      - It uses only rank, so BM25's unbounded scores and cosine's [-1,1] never
        need to be normalized onto a common scale (the thing that makes naive
        score-addition fail).
      - The constant k (convention 60) damps the influence of very top ranks so
        a single retriever can't completely dominate — a doc ranked #1 in one
        list and absent from the other still competes with a doc ranked #3 in
        both. This is exactly what lets a dense-only or light-only winner surface
        when it's the right tool for the query.

    Args:
        ranked_lists: e.g. [bm25_hits, dense_hits]; each already in rank order.
        k: RRF damping constant.
        top_k: how many fused results to return.

    Returns: fused Hits, score = RRF score, highest first.
    """
    fused: dict[tuple[str, int], float] = defaultdict(float)
    # Keep one representative Hit per (doc_id, chunk_index) so we can return text.
    representative: dict[tuple[str, int], Hit] = {}
    for hits in ranked_lists:
        for rank, hit in enumerate(hits):
            key = (hit.doc_id, hit.chunk_index)
            fused[key] += 1.0 / (k + rank)
            representative.setdefault(key, hit)

    ordered = sorted(fused.items(), key=lambda kv: kv[1], reverse=True)
    out: list[Hit] = []
    for key, score in ordered[:top_k]:
        base = representative[key]
        # Re-emit with the fused score so callers can see the combined ranking.
        out.append(Hit(doc_id=base.doc_id, chunk_index=base.chunk_index, score=score, text=base.text))
    return out


class HybridRetriever:
    """Bundles a BM25 index + a dense store and fuses their results.

    Why a class: folder code wants one object with `.search(query)` that returns
    the fused ranking, plus the option to also inspect each retriever alone for
    the bake-off table. Holding both indexes together also guarantees they were
    built over the SAME chunk set (a common source of subtle eval bugs).
    """

    def __init__(self, bm25_index, dense_store, *, reranker: Reranker | None = None):
        self._bm25 = bm25_index
        self._dense = dense_store
        # Optional rerank stage applied AFTER fusion (production pattern).
        self._reranker = reranker

    def search(self, query: str, k: int = 5, *, pool: int = 10) -> list[Hit]:
        """Fused search. Pull a `pool` from each retriever, RRF, then rerank.

        WHY pool > k: fusion needs enough candidates from each side to find
        agreement; we fetch `pool` (default 10) per retriever, fuse, then trim to
        `k`. If a reranker is set, it reorders the fused pool before the trim —
        modeling "retrieve broad, rerank precise".
        """
        bm25_hits = self._bm25.search(query, k=pool)
        dense_hits = self._dense.search(query, k=pool)
        fused = reciprocal_rank_fusion([bm25_hits, dense_hits], top_k=pool)
        if self._reranker is not None:
            fused = self._reranker(query, fused)
        return fused[:k]

    def search_all(self, query: str, k: int = 5) -> dict[str, list[Hit]]:
        """Return light/dense/hybrid results together for the bake-off table.

        This is what folder 01 prints side-by-side to make the §3.3 lesson
        empirical: the same query, three methods, visibly different winners.
        """
        return {
            "light": self._bm25.search(query, k=k),
            "dense": self._dense.search(query, k=k),
            "hybrid": self.search(query, k=k),
        }


if __name__ == "__main__":
    # Self-demo: fuse two tiny ranked lists and show RRF surfacing a both-lists doc.
    a = [Hit("rare_id", 0, 9.0, "E1342 shard restart"), Hit("cooler", 0, 3.0, "cpu cooler guide")]
    b = [Hit("saturation", 0, 0.7, "cpu saturation"), Hit("rare_id", 0, 0.4, "E1342 shard restart")]
    for h in reciprocal_rank_fusion([a, b], top_k=3):
        print(f"  rrf={h.score:.4f}  {h.doc_id}")
