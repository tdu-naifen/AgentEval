"""index.py — build the retrieval stack (BM25 + dense + hybrid) from chunks.

Purpose: the one place folder 01 turns documents into a queryable retrieval
stack. It offers two chunk shapes — whole-document (one vector per doc, for the
document-level bake-off) and real `chunk_document` chunks (for the chunking
ablation) — and builds the light/dense/hybrid retrievers over whichever it is
given. It also owns a *single shared dense embedder* so the ablation can build a
dozen indexes without reloading the ONNX model each time.

Interview concept: *Ingest decisions (granularity) and Retrieve engines are
separate, swappable layers.* Keeping the chunk shape independent of the retriever
build is what lets us hold the retrievers fixed and sweep only chunking (the
ablation), or hold chunking fixed and compare retrievers (the bake-off), without
the two concerns contaminating each other.

Where it sits in the loop: the boundary between Ingest (chunk) and Retrieve
(index). Everything in run.py builds on these two functions.

Maps to spec §3.1–§3.4 (retrieval stack) and §4 (01_rag_pipeline). The whole-doc
note mirrors spikes/verify_collision.py so the bake-off reproduces the headline.
"""

from __future__ import annotations

# Allow BOTH `uv run python 01_rag_pipeline/index.py` (direct self-test) and
# `import index` from run.py. Run directly, `shared` is not yet registered, so the
# absolute `from shared...` imports below would fail; bootstrap the alias once.
# No-op when run.py already did it (importlib caches; the path insert is benign).
if __package__ in (None, ""):
    import importlib
    import pathlib
    import sys

    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
    importlib.import_module("00_shared")

from types import SimpleNamespace

from shared.corpus.corpus import Document
from shared.retrieval.chunk import Chunk, chunk_document
from shared.retrieval.embed_dense import DenseEmbedder, get_embedder
from shared.retrieval.embed_light import BM25Index
from shared.retrieval.hybrid import HybridRetriever
from shared.retrieval.store import DenseStore

# Module-level cache for the dense embedder. WHY: the fastembed model is an ONNX
# transformer whose construction downloads/loads ~133 MB; the ablation builds
# many indexes, and each DenseStore.from_chunks would otherwise reload it. We load
# it once and inject the SAME instance into every store. (Query and corpus must be
# embedded by the same model anyway — sharing the instance guarantees that.)
_SHARED_EMBEDDER: DenseEmbedder | None = None


def get_shared_embedder() -> DenseEmbedder:
    """Return a process-wide dense embedder, constructing it at most once.

    This is the latency lever for the whole demo: load the contextual embedder a
    single time, then reuse it for the bake-off and every ablation cell so the
    run stays inside its ~1-minute budget.
    """
    global _SHARED_EMBEDDER
    if _SHARED_EMBEDDER is None:
        _SHARED_EMBEDDER = get_embedder()  # repo default = contextual fastembed
    return _SHARED_EMBEDDER


def whole_doc_chunks(docs: list[Document]) -> list[SimpleNamespace]:
    """One pseudo-chunk per document (the whole text) for the document-level bake-off.

    WHY whole-doc here: the headline collision lesson is about which *document*
    wins, so we embed each doc as a single vector — exactly what
    spikes/verify_collision.py does. Splitting a long runbook into sections would
    let a short, tightly-focused doc edge it on cosine and muddy the lesson; the
    chunking ablation is the separate place we study sub-document granularity.
    """
    # Duck-typed shape the retrievers expect: .doc_id / .index / .text.
    return [SimpleNamespace(doc_id=d.id, index=0, text=d.text, heading=None) for d in docs]


def chunk_corpus(
    docs: list[Document], *, strategy: str, size: int, overlap: int
) -> list[Chunk]:
    """Chunk every document with one strategy/size/overlap — the ablation's input.

    Flattens all docs into a single chunk list (each Chunk still carries its
    doc_id, so document-level metrics can group by it). This is the Ingest knob
    the ablation sweeps; the retriever build below stays identical across configs
    so any change in recall is attributable to chunking alone.
    """
    chunks: list[Chunk] = []
    for d in docs:
        chunks.extend(chunk_document(d.text, d.id, strategy=strategy, size=size, overlap=overlap))
    return chunks


def build_stack(chunks: list, *, embedder: DenseEmbedder | None = None) -> HybridRetriever:
    """Build BM25 + dense + hybrid over `chunks` and return the HybridRetriever.

    The HybridRetriever bundles all three (`.search_all` exposes light/dense/
    hybrid for the bake-off table), and holding them together guarantees they
    index the SAME chunk set — a common, silent source of eval bugs. We reuse the
    shared embedder by default so repeated builds stay cheap.
    """
    bm25 = BM25Index(chunks)
    dense = DenseStore.from_chunks(chunks, embedder=embedder or get_shared_embedder())
    # reranker=None: RRF fusion alone already fixes both planted collisions, so we
    # keep the stack torch-free and the lesson uncluttered (rerank is folder 05's).
    return HybridRetriever(bm25, dense, reranker=None)


if __name__ == "__main__":
    # Self-demo: build both shapes and show they answer a query.
    # Run: uv run python 01_rag_pipeline/index.py
    from shared.corpus.corpus import load_corpus

    docs = load_corpus()
    wd = build_stack(whole_doc_chunks(docs))
    print("[whole-doc] top hybrid for 'pegging CPU':",
          [h.doc_id for h in wd.search("why is my service pegging CPU", k=3)])
    cc = chunk_corpus(docs, strategy="structural", size=256, overlap=32)
    st = build_stack(cc)
    print(f"[chunked] {len(cc)} chunks; top hybrid for 'E1342':",
          [h.doc_id for h in st.search("error E1342 on shard restart", k=3)])
