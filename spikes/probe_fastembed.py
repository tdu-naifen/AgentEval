"""Decisive probe: does fastembed (contextual ONNX) reproduce the CPU collision?

model2vec is STATIC (bag-of-token) -> it behaves like soft-BM25 and the
cooler doc's literal "CPU" repetition wins dense too. A contextual transformer
should understand "pegging CPU" ~ "processor saturated" and rank the runbook #0.

Zero copilot cost. Tests the smallest fastembed model (BAAI/bge-small-en-v1.5,
~133MB ONNX int8 available). Prints whether BOTH collisions hold.
"""
import sys, importlib, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
importlib.import_module("00_shared")

import numpy as np
from shared.corpus import corpus
from shared.retrieval import chunk as chunkmod
from shared.retrieval.embed_light import BM25Index


class FastEmbedEmbedder:
    def __init__(self, model_name="BAAI/bge-small-en-v1.5"):
        from fastembed import TextEmbedding
        self._m = TextEmbedding(model_name=model_name)
        self._name = model_name
        self._dim = len(next(iter(self._m.embed(["x"]))))

    @property
    def dim(self):
        return self._dim

    def encode(self, texts):
        if not texts:
            return np.zeros((0, self._dim), dtype=np.float32)
        return np.asarray(list(self._m.embed(list(texts))), dtype=np.float32)


def doc_rank(hits):
    out = []
    for h in hits:
        if h.doc_id not in [d for d, _ in out]:
            out.append((h.doc_id, h.score))
    return out


def main():
    docs = corpus.load_corpus()
    chunks = []
    for d in docs:
        chunks.extend(chunkmod.chunk_document(d.text, d.id, strategy="structural", size=512))
    print(f"{len(docs)} docs -> {len(chunks)} chunks")

    emb = FastEmbedEmbedder()
    print(f"fastembed model={emb._name} dim={emb.dim}")
    mat = emb.encode([c.text for c in chunks])
    norms = np.linalg.norm(mat, axis=1, keepdims=True); norms[norms == 0] = 1
    mat = mat / norms
    meta = [(c.doc_id, c.index) for c in chunks]
    bm25 = BM25Index(chunks)

    def dense_rank(q, k=25):
        qv = emb.encode([q])[0]; qv = qv / (np.linalg.norm(qv) or 1)
        sims = mat @ qv
        order = np.argsort(sims)[::-1]
        out = []
        for i in order:
            did = meta[int(i)][0]
            if did not in [d for d, _ in out]:
                out.append((did, float(sims[int(i)])))
            if len(out) >= k:
                break
        return out

    ok = {}
    for q, tag in [("why is my service pegging CPU", "Q1-intent"),
                   ("error E1342 on shard restart", "Q2-rareid")]:
        print(f"\nquery: {q!r}")
        b = doc_rank(bm25.search(q, 25)); bn = [x for x, _ in b]
        d = dense_rank(q); dn = [x for x, _ in d]; dsc = dict(d)
        print("  BM25 top5 :", bn[:5])
        print("  DENSE top5:", dn[:5])
        for tgt in ["cpu_saturation_runbook", "cpu_cooler_buying_guide",
                    "shard_restart_e1342", "shard_rebalance_runbook", "postmortem_shard_e1342"]:
            if tgt in bn or tgt in dn:
                br = bn.index(tgt) if tgt in bn else 99
                dr = dn.index(tgt) if tgt in dn else 99
                print(f"    {tgt:28s} BM25 rank={br:2d}  DENSE rank={dr:2d} cos={dsc.get(tgt,0):.3f}")
        if tag == "Q1-intent":
            ok["q1_dense_wins"] = dn.index("cpu_saturation_runbook") == 0 if "cpu_saturation_runbook" in dn else False
            ok["q1_bm25_collides"] = ("cpu_cooler_buying_guide" in bn) and bn.index("cpu_cooler_buying_guide") <= 1
        else:
            e_b = bn.index("shard_restart_e1342") if "shard_restart_e1342" in bn else 99
            e_d = dn.index("shard_restart_e1342") if "shard_restart_e1342" in dn else 99
            ok["q2_light_wins"] = e_b == 0
    print("\nPREDICATES:", ok)
    print("=> Q1 collision (dense wins, bm25 collides):", ok.get("q1_dense_wins") and ok.get("q1_bm25_collides"))


if __name__ == "__main__":
    main()
