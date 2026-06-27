"""End-to-end smoke of the WHOLE 00_shared backbone (no copilot calls).

Proves the public API every folder will import actually works, exactly as
documented in 00_shared/API.md. Copilot-touching bits (llm.ask) are smoke-tested
separately to stay economical with copilot calls.
"""
import importlib
import pathlib
import sys

# THE import convention every folder's run.py uses (documented in API.md).
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
importlib.import_module("00_shared")

from types import SimpleNamespace as C

from shared.corpus import corpus
from shared.retrieval import chunk as chunkmod
from shared.retrieval.embed_light import BM25Index
from shared.retrieval.hybrid import HybridRetriever, reciprocal_rank_fusion
from shared.retrieval.store import DenseStore
from shared.mcp_tools.tools import CorpusTools
from shared import trace as tracemod

ok = True

# 1. corpus + golden
docs = corpus.load_corpus()
golden = corpus.load_golden()
assert len(docs) >= 30, len(docs)
assert any(g.id == "g001" for g in golden)
print(f"[1] corpus: {len(docs)} docs, {len(golden)} golden rows  OK")

# 2. chunking (3 strategies)
sample = docs[0].text
for strat in ("fixed", "recursive", "structural"):
    cs = chunkmod.chunk_document(sample, docs[0].id, strategy=strat, size=128, overlap=16)
    assert cs and all(c.text for c in cs)
print("[2] chunkers fixed/recursive/structural  OK")

# 3. build whole-doc index + query light/dense/hybrid
chunks = [C(doc_id=d.id, index=0, text=d.text, heading=None) for d in docs]
bm25 = BM25Index(chunks)
dense = DenseStore.from_chunks(chunks)              # default backend = fastembed
hybrid = HybridRetriever(bm25, dense)
q = "why is my service pegging CPU"
light_top = bm25.search(q, 1)[0].doc_id
dense_top = dense.search(q, 1)[0].doc_id
print(f"[3] index built ({len(dense)} vecs, dim={dense._embedder.dim}); "
      f"light#0={light_top} dense#0={dense_top}  OK")
assert light_top == "cpu_cooler_buying_guide", light_top         # lexical collision
assert dense_top == "cpu_saturation_runbook", dense_top          # semantic win
print("[3b] headline collision holds (light=cooler, dense=runbook)  OK")

# 4. RRF fusion primitive
fused = reciprocal_rank_fusion([bm25.search(q, 5), dense.search(q, 5)], top_k=3)
assert fused and fused[0].score > 0
print("[4] RRF fusion  OK")

# 5. MCP tools logic (progressive disclosure + guardrails)
t = CorpusTools(max_calls=20)
r = t.search_corpus("error E1342 on shard restart", k=2)
assert r["ok"] and r["results"][0]["id"] == "shard_restart_e1342"
assert t.get_doc_summary(r["results"][0]["id"])["ok"]
assert t.get_doc(r["results"][0]["id"])["ok"]
assert not t.propose_action("delete_everything")["ok"]            # whitelist refusal
pid = t.propose_action("truncate_wal", target="shard-7")["action_id"]
assert t.apply_action_dry_run(pid)["would_succeed"]
assert t.mark_done({"answer": "ok"})["ok"] and t.is_done()
print("[5] MCP tools: disclosure + whitelist + dry-run + terminal  OK")

# 6. trace writer
import tempfile, os, json
tp = os.path.join(tempfile.gettempdir(), "agenteval_e2e_trace.jsonl")
if os.path.exists(tp): os.remove(tp)
with tracemod.start_trace("e2e", path=tp, query=q) as tr:
    tr.log_step("retrieval", ids=[dense_top], method="dense")
    tr.log_step("output", answer="...")
lines = [json.loads(l) for l in open(tp)]
assert lines[0]["event"] == "trace_start" and lines[-1]["event"] == "trace_end"
print(f"[6] trace: {len(lines)} lines written  OK")

print("\nALL BACKBONE SMOKE CHECKS PASSED" if ok else "FAILED")
