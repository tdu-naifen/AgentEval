"""Probe both model2vec models under the REAL chunking path (structural, 139 chunks).

Zero copilot cost. Goal: find a default that reproduces BOTH planted collisions
on the actual corpus, not toy sentences. Prints per-doc dense cosine + BM25 rank
so tuning is driven by real numbers.

Collision targets:
  Q1 "why is my service pegging CPU"  -> DENSE must rank saturation_runbook #0,
      BM25 must rank cpu_cooler_buying_guide in top-2 (lexical CPU collision).
  Q2 "error E1342 on shard restart"   -> BM25 must rank shard_restart_e1342 #0
      AND beat DENSE's rank for it (light wins on rare id).
"""
import sys, importlib, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
importlib.import_module("00_shared")

from shared.corpus import corpus
from shared.retrieval import chunk as chunkmod
from shared.retrieval.embed_light import BM25Index
from shared.retrieval.embed_dense import Model2VecEmbedder
from shared.retrieval.store import DenseStore


def doc_rank(hits):
    out = []
    for h in hits:
        if h.doc_id not in [d for d, _ in out]:
            out.append((h.doc_id, h.score))
    return out


def probe(model_name, chunk_strategy="structural", size=512):
    print(f"\n{'='*72}\nMODEL={model_name}  chunk={chunk_strategy}/{size}\n{'='*72}")
    docs = corpus.load_corpus()
    chunks = []
    for d in docs:
        chunks.extend(chunkmod.chunk_document(d.text, d.id, strategy=chunk_strategy, size=size))
    bm25 = BM25Index(chunks)
    dense = DenseStore.from_chunks(chunks, embedder=Model2VecEmbedder(model_name))
    print(f"{len(docs)} docs -> {len(chunks)} chunks")

    for q in ["why is my service pegging CPU", "error E1342 on shard restart"]:
        print(f"\nquery: {q!r}")
        b = doc_rank(bm25.search(q, 25))
        d = doc_rank(dense.search(q, 25))
        bnames = [x for x, _ in b]
        dnames = [x for x, _ in d]
        dscore = dict(d)
        print("  BM25 top5 :", bnames[:5])
        print("  DENSE top5:", dnames[:5])
        for tgt in ["cpu_saturation_runbook", "cpu_cooler_buying_guide",
                    "shard_restart_e1342", "shard_rebalance_runbook", "postmortem_shard_e1342"]:
            if tgt in bnames or tgt in dnames:
                br = bnames.index(tgt) if tgt in bnames else 99
                dr = dnames.index(tgt) if tgt in dnames else 99
                print(f"    {tgt:28s} BM25 rank={br:2d}  DENSE rank={dr:2d} cos={dscore.get(tgt,0):.3f}")


if __name__ == "__main__":
    probe("minishlab/potion-base-8M")
    probe("minishlab/potion-retrieval-32M")
