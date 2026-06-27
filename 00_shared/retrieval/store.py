"""store.py — numpy brute-force cosine vector store (transparent, no FAISS).

Purpose: hold dense chunk embeddings and answer nearest-neighbor queries by
explicit cosine similarity. At ~50 docs this is instant, and crucially the math
is *visible* — a reader sees normalize -> dot-product -> top-k, not a black-box
index.

Interview concept: *a vector store is just normalized dot products + top-k.*
Teaching beats production here: FAISS/HNSW matter at millions of vectors, but at
this scale they would only hide the one idea worth understanding. We compute the
full similarity vector so the demo can print actual numbers (spec §3.3).

Where it sits in the loop: the dense half of Retrieve — built from
embed_dense.py vectors, queried by hybrid.py and folder code.

Maps to spec §3.3 ("numpy brute-force cosine store, no FAISS") and §6 risk row
(avoid FAISS wheels on Py3.14).
"""

from __future__ import annotations

# Allow BOTH `uv run python .../store.py` (direct, for the self-demo) and
# `from shared.retrieval import store` (package). Run directly, this file has no
# parent package, so relative imports below would fail; we bootstrap the package
# context once, then proceed. No-op when imported normally.
if __package__ in (None, ""):
    import importlib
    import pathlib
    import sys

    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
    importlib.import_module("00_shared")  # registers the `shared` alias
    __package__ = "shared.retrieval"

import numpy as np

from .embed_dense import DenseEmbedder, get_embedder
from .embed_light import Hit


def _l2_normalize(mat: np.ndarray) -> np.ndarray:
    """Row-normalize so a dot product equals cosine similarity.

    WHY normalize up front: cosine(a,b) = (a·b)/(|a||b|). If we normalize every
    vector once at index time, a query against the matrix is a single matmul and
    each entry is already the cosine — no per-query division. This is the trick
    that makes brute-force cosine both simple and fast enough here.
    """
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0] = 1.0  # avoid divide-by-zero for empty/degenerate rows
    return mat / norms


class DenseStore:
    """An in-memory cosine store over chunk embeddings.

    Build with `DenseStore.from_chunks(chunks)`; query with `search(query, k)`.
    Owns the embedder so a query string is embedded with the *same* model as the
    corpus (mismatched query/corpus embedders is a classic silent retrieval bug).
    """

    def __init__(self, embedder: DenseEmbedder):
        self._embedder = embedder
        self._matrix: np.ndarray | None = None  # (n_chunks, dim), L2-normalized
        self._meta: list[tuple[str, int, str]] = []  # (doc_id, chunk_index, text)

    @classmethod
    def from_chunks(
        cls, chunks: list, *, backend: str | None = None, embedder: DenseEmbedder | None = None
    ) -> "DenseStore":
        """Embed `chunks` and build the store. The normal construction path.

        `embedder` can be injected (tests, or to share one model across stores);
        otherwise we resolve the default via get_embedder() — the single place
        the concrete embedder is chosen. `backend` ("fastembed"/"model2vec"/
        "hashing") selects which embedder to build when none is injected; it
        defaults to the repo default (contextual fastembed).
        """
        emb = embedder or get_embedder(backend)
        store = cls(emb)
        store._meta = [(c.doc_id, c.index, c.text) for c in chunks]
        vectors = emb.encode([c.text for c in chunks])
        store._matrix = _l2_normalize(vectors)
        return store

    def search(self, query: str, k: int = 5) -> list[Hit]:
        """Return the top-`k` chunks by cosine similarity to `query`.

        The body is the whole lesson: embed the query, normalize, one dot product
        against the corpus matrix, take the k largest. Scores ARE cosines in
        [-1, 1], so they're directly interpretable in a demo (unlike BM25).
        """
        if self._matrix is None or not self._meta:
            raise ValueError("DenseStore is empty; build it with from_chunks()")
        q = _l2_normalize(self._embedder.encode([query]))[0]
        sims = self._matrix @ q  # (n_chunks,) cosine similarities
        # argpartition would be faster, but argsort keeps the demo obvious and is
        # trivial at ~50 chunks. Descending order = most similar first.
        order = np.argsort(sims)[::-1][:k]
        hits: list[Hit] = []
        for i in order:
            doc_id, chunk_index, text = self._meta[int(i)]
            hits.append(Hit(doc_id=doc_id, chunk_index=chunk_index, score=float(sims[int(i)]), text=text))
        return hits

    def __len__(self) -> int:
        return len(self._meta)


if __name__ == "__main__":
    # Self-demo: build a tiny store and show cosine ranking.
    from types import SimpleNamespace as C

    chunks = [
        C(doc_id="cpu_saturation", index=0, text="CPU saturation runbook: service CPU pegged at 100%, find hot threads and throttle"),
        C(doc_id="cpu_cooler", index=0, text="How to choose a CPU cooler: air vs liquid, socket compatibility, noise"),
        C(doc_id="disk_io", index=0, text="Disk I/O latency runbook: high iowait, check the storage backend"),
    ]
    store = DenseStore.from_chunks(chunks)
    print(f"[store] {len(store)} chunks, dim={store._embedder.dim}")
    for h in store.search("why is my service pegging CPU", k=3):
        print(f"  cos={h.score:.3f}  {h.doc_id}")
