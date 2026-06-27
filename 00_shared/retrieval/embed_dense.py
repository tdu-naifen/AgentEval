"""embed_dense.py — torch-free dense embedder (semantic / intent matching).

Purpose: turn text into dense vectors that capture *meaning*, so a query like
"why is my service pegging CPU" retrieves the CPU-saturation runbook even though
they share few exact words. This is the other half of the §3.3 lesson: dense
wins on intent, loses on rare exact identifiers.

Interview concept: *embeddings encode semantics, not surface form — but only if
the embedder is contextual.* The headline teaching demo is that dense retrieval
demotes the lexical `CPU` collision (the cooler buying guide) and ranks the
semantically-relevant runbook first — the failure lexical retrieval cannot avoid.

Where it sits in the loop: a Retrieve engine, feeding store.py (cosine) and
hybrid.py (fusion).

Maps to spec §3.3 and §6 risk row "torch/FAISS wheels missing on Py3.14 ->
torch-free embedder, pluggable, verified at build time".

Design choice (build-day, proven in spikes/ — see API.md "Dense embedder"):
- DEFAULT = fastembed `BAAI/bge-small-en-v1.5`: a *contextual* transformer run
  via ONNX runtime (NO torch). ~133 MB int8 ONNX, downloads once, fast CPU
  inference, output already L2-normalized, dim 384. On the headline query it
  ranks cpu_saturation_runbook #1 dense while pushing the cpu_cooler distractor
  OUT of the dense top-10 — the lesson the repo is built around.
- WHY NOT model2vec (the obvious lighter pick): model2vec is a *static*
  (bag-of-token) embedder — embedding is a token->vector lookup + mean-pool. That
  means it behaves like soft-BM25 and CANNOT separate the `CPU` collision: the
  cooler guide's literal `CPU` repetition makes it model2vec's dense #0 too
  (measured cos 0.599 vs runbook 0.416). We keep `Model2VecEmbedder` below as a
  deliberate *contrast* you can swap in to SEE static embeddings fail the lesson —
  itself an interview-worthy point (static vs contextual embeddings).
- LAST RESORT = a clearly-labeled HASHING embedder so demos still run offline if
  neither installs; it is lexical, so it will NOT reproduce the intent lesson and
  warns loudly.

The concrete pick is a one-line swap via `DEFAULT_BACKEND` / `get_embedder()`,
honoring the §6 "embedder is pluggable" mitigation.
"""

from __future__ import annotations

import hashlib
import warnings
from typing import Protocol

import numpy as np

# One-line swap point for the whole repo's dense retrieval.
#   "fastembed"  -> contextual ONNX transformer (DEFAULT; reproduces the lesson)
#   "model2vec"  -> static bag-of-token embedder (contrast: fails the lesson)
#   "hashing"    -> offline lexical fallback (last resort; warns)
DEFAULT_BACKEND = "fastembed"

# Default model id per backend. bge-small is the smallest strong English model
# fastembed ships as ONNX; potion-base-8M is model2vec's light default.
DEFAULT_FASTEMBED_MODEL = "BAAI/bge-small-en-v1.5"
DEFAULT_MODEL2VEC_MODEL = "minishlab/potion-base-8M"

# Back-compat alias: earlier code/imports referenced DEFAULT_MODEL. Keep it
# pointing at the *active* default model so existing call sites keep working.
DEFAULT_MODEL = DEFAULT_FASTEMBED_MODEL


class DenseEmbedder(Protocol):
    """The pluggable embedder interface — the contract store.py depends on.

    WHY a Protocol: the concrete model is an implementation detail we want to
    swap in one place (fastembed today, model2vec or something else tomorrow)
    without touching the store or hybrid code. Anything with
    `encode(list[str]) -> np.ndarray` and a `dim` works. This is the §6
    "embedder is pluggable" mitigation made real.
    """

    @property
    def dim(self) -> int:
        ...

    def encode(self, texts: list[str]) -> np.ndarray:
        """Return an (len(texts), dim) float32 matrix of embeddings."""
        ...


class FastEmbedEmbedder:
    """Contextual dense embedder via fastembed (ONNX runtime, torch-free).

    fastembed runs a real transformer encoder (here BGE-small) through ONNX, so
    unlike a static table it understands context: "pegging CPU" embeds near
    "processor saturated" even with no shared tokens. That contextual step is
    exactly what lets dense retrieval beat the lexical `CPU` collision — the
    repo's headline lesson. Loaded lazily so importing this module never triggers
    the one-time model download.
    """

    def __init__(self, model_name: str = DEFAULT_FASTEMBED_MODEL):
        from fastembed import TextEmbedding  # lazy: import/download cost only if used

        # Downloads the ONNX weights once to the fastembed cache, then loads from
        # disk on later runs.
        self._model = TextEmbedding(model_name=model_name)
        self._name = model_name
        # Probe dim once so the store can pre-size arrays. fastembed yields one
        # numpy vector per input; take the length of the first.
        self._dim = len(next(iter(self._model.embed(["x"]))))

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def name(self) -> str:
        return self._name

    def encode(self, texts: list[str]) -> np.ndarray:
        """Embed a batch; returns float32 (n, dim). Empty input -> (0, dim).

        fastembed returns already-L2-normalized vectors, but store.py normalizes
        again defensively — double-normalizing a unit vector is a no-op, and it
        keeps the store correct for embedders that DON'T normalize (model2vec).
        """
        if not texts:
            return np.zeros((0, self._dim), dtype=np.float32)
        # .embed returns a generator of (dim,) arrays; stack into a matrix.
        return np.asarray(list(self._model.embed(list(texts))), dtype=np.float32)


class Model2VecEmbedder:
    """Static-embedding model via model2vec (torch-free, numpy lookup + mean-pool).

    KEPT AS A TEACHING CONTRAST, not the default. model2vec distills a sentence
    transformer into a static token->vector table, so embedding is a lookup +
    mean-pool: extremely fast and dependency-light, but *non-contextual*. The
    interview point: a static embedder is essentially soft bag-of-words, so it
    collides on the same lexical token BM25 does and CANNOT demonstrate
    "dense wins on intent" (it ranks the CPU-cooler distractor #0 too). Swap it in
    via `get_embedder(backend="model2vec")` to watch the lesson fail — that
    contrast is the clearest way to explain why contextual embeddings matter.
    """

    def __init__(self, model_name: str = DEFAULT_MODEL2VEC_MODEL):
        from model2vec import StaticModel  # lazy: import cost only if used

        # Downloads once to the HF cache, then loads from disk on later runs.
        self._model = StaticModel.from_pretrained(model_name)
        self._name = model_name
        # Probe dim once so the store can pre-size arrays.
        self._dim = int(self._model.encode(["x"]).shape[1])

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def name(self) -> str:
        return self._name

    def encode(self, texts: list[str]) -> np.ndarray:
        """Embed a batch; returns float32 (n, dim). Empty input -> (0, dim)."""
        if not texts:
            return np.zeros((0, self._dim), dtype=np.float32)
        return np.asarray(self._model.encode(texts), dtype=np.float32)


class HashingEmbedder:
    """Last-resort embedder: hashed bag-of-tokens. NOT semantic — clearly labeled.

    Exists ONLY so the repo still runs offline if neither fastembed nor model2vec
    can be installed/downloaded (spec's explicit "if both fail, implement a
    clearly-labeled fallback"). It hashes tokens into a fixed-dim vector — it
    captures lexical overlap, so it will NOT reproduce the dense-wins-on-intent
    lesson. We emit a loud warning so nobody mistakes a degraded demo for the real
    thing.
    """

    def __init__(self, dim: int = 256):
        self._dim = dim
        self._name = "hashing-fallback"
        warnings.warn(
            "Using HashingEmbedder fallback: embeddings are NOT semantic, so the "
            "dense-vs-lexical intent demo will NOT reproduce. Install fastembed "
            "(`uv add fastembed`) for real contextual dense retrieval.",
            RuntimeWarning,
            stacklevel=2,
        )

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def name(self) -> str:
        return self._name

    def encode(self, texts: list[str]) -> np.ndarray:
        import re

        out = np.zeros((len(texts), self._dim), dtype=np.float32)
        for r, text in enumerate(texts):
            for tok in re.findall(r"[a-z0-9]+", text.lower()):
                # Stable per-token bucket via md5 so runs are reproducible.
                h = int(hashlib.md5(tok.encode()).hexdigest(), 16) % self._dim
                out[r, h] += 1.0
        return out


# Construction order tried when a backend isn't explicitly forced. fastembed is
# first because it is the only one that reproduces the headline lesson; model2vec
# is the static contrast; hashing is the offline last resort.
_BACKENDS = {
    "fastembed": lambda model: FastEmbedEmbedder(model or DEFAULT_FASTEMBED_MODEL),
    "model2vec": lambda model: Model2VecEmbedder(model or DEFAULT_MODEL2VEC_MODEL),
    "hashing": lambda model: HashingEmbedder(),
}


def get_embedder(backend: str | None = None, model_name: str | None = None) -> DenseEmbedder:
    """Return a dense embedder, falling back loudly if the choice is unavailable.

    This is the single place the concrete embedder is chosen — folders and
    store.py call this, never a concrete class, honoring the pluggable design.

    Args:
        backend: "fastembed" (default), "model2vec" (static contrast), or
            "hashing" (offline last resort). Defaults to DEFAULT_BACKEND.
        model_name: override the backend's default model id (ignored for hashing).

    Behavior: if the requested backend can't be constructed (missing dep, no
    network for the first download), we degrade in a fixed order
    fastembed -> model2vec -> hashing, warning at each step, so a demo always
    gets *some* embedder rather than crashing. Only the hashing tier fails to
    reproduce the intent lesson, and it says so.
    """
    chosen = backend or DEFAULT_BACKEND
    if chosen not in _BACKENDS:
        raise ValueError(f"unknown embedder backend {chosen!r}; choose from {list(_BACKENDS)}")

    # Try the requested backend, then degrade through the remaining tiers in a
    # fixed, documented order. Hashing never raises, so the loop always returns.
    order = [chosen] + [b for b in ("fastembed", "model2vec", "hashing") if b != chosen]
    last_exc: Exception | None = None
    for i, b in enumerate(order):
        try:
            return _BACKENDS[b](model_name)
        except Exception as e:  # ImportError, network/download failure, etc.
            last_exc = e
            nxt = order[i + 1] if i + 1 < len(order) else "(none)"
            warnings.warn(
                f"dense embedder backend {b!r} unavailable ({e!r}); falling back to {nxt}.",
                RuntimeWarning,
                stacklevel=2,
            )
    # Unreachable: hashing always constructs. Guard anyway for clarity.
    raise RuntimeError(f"no dense embedder could be constructed: {last_exc!r}")


if __name__ == "__main__":
    # Self-demo: confirm the DEFAULT (contextual) embedder separates the headline
    # collision, and contrast it with the static model2vec embedder failing it.
    # Run: uv run python 00_shared/retrieval/embed_dense.py
    def cos(a, b):
        return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))

    texts = [
        "why is my service pegging CPU",
        "CPU Saturation Root-Cause Runbook: the processor is maxed out and "
        "utilization is pinned near 100 percent; profile hot threads and shed load",
        "How to choose a CPU cooler: air vs liquid, socket compatibility, noise",
    ]
    for backend in ("fastembed", "model2vec"):
        try:
            emb = get_embedder(backend)
        except Exception as e:  # pragma: no cover - environment dependent
            print(f"[embed_dense] {backend} unavailable: {e!r}")
            continue
        q, runbook, cooler = emb.encode(texts)
        name = getattr(emb, "name", type(emb).__name__)
        verdict = "dense WINS (runbook>cooler)" if cos(q, runbook) > cos(q, cooler) else "FAILS (cooler>=runbook)"
        print(f"\n[{backend}] model={name} dim={emb.dim}")
        print(f"  cos(query, saturation-runbook) = {cos(q, runbook):.3f}")
        print(f"  cos(query, cpu-cooler-guide)   = {cos(q, cooler):.3f}  -> {verdict}")
    print("\nNote: model2vec is static (bag-of-token) so it tends to FAIL the intent "
          "separation — that contrast is the teaching point; fastembed is the default.")
