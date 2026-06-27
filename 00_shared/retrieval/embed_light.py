"""embed_light.py — BM25 lexical retriever (exact-token / rare-identifier match).

Purpose: a zero-download lexical retriever. BM25 ranks documents by exact term
overlap with the query, weighting rare terms heavily and saturating term
frequency. It is the right tool when the query hinges on a specific token a
dense model would smear — a rare error code like `E1342`, a flag name, an IP.

Interview concept: *lexical retrieval wins on exact/rare identifiers and loses
on intent.* This is one half of the symmetric §3.3 lesson. BM25 will also
cheerfully "succeed" on a query like "service pegging CPU" by matching the token
`CPU` in an irrelevant *CPU cooler buying guide* — returning a document while
the context is semantically wrong. That failure is the whole point: retrieval
metrics can look fine while the retrieved context poisons reasoning.

Where it sits in the loop: a Retrieve engine. Paired with embed_dense.py and
fused in hybrid.py.

Maps to spec §3.3 (the bake-off table) and §4 (01_rag_pipeline).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from rank_bm25 import BM25Okapi

# A small English stopword set. WHY filter stopwords in a lexical retriever:
# conversational query words ("why", "my", "is") are often RARE in a technical
# corpus, so BM25's IDF would weight them heavily and let an irrelevant doc that
# merely contains "my" outrank the on-topic one. Real BM25 pipelines strip
# stopwords for exactly this reason; doing so focuses lexical matching on content
# terms (here: the token "cpu"), which is what makes the §3.3 collision a clean,
# stable teaching example instead of an artifact of stopword noise.
_STOPWORDS = frozenset(
    """
    a an and are as at be but by for from has have how i in is it its my of on
    or that the their them then there these this to was what when where which
    who why will with you your do does did me we he she they
    """.split()
)


@dataclass
class Hit:
    """One retrieval result: which chunk, and how strongly it scored.

    A shared shape across light/dense/hybrid so folder code can compare methods
    apples-to-apples. `doc_id`+`chunk_index` identify the source; `score` is
    method-specific (BM25 score, cosine similarity, or fused rank) so only
    *order within a method* is directly meaningful.
    """

    doc_id: str
    chunk_index: int
    score: float
    text: str


def tokenize(text: str) -> list[str]:
    """Lowercase word/identifier tokenizer tuned to keep error codes intact.

    WHY a custom regex: the default split would shatter `E1342` or `shard-7`
    into pieces and destroy the exact-match signal BM25 exists to capture. We
    keep alphanumerics together (so `E1342` stays one token) and lowercase for
    case-insensitive matching. This single choice is what lets the §3.3 "light
    wins on rare identifiers" demo actually work.

    We then drop stopwords (see `_STOPWORDS`) so high-IDF conversational words in
    a natural-language query ("why is my ...") don't hijack the ranking. We never
    drop a token shorter than it looks important: identifiers like `e1342` and
    `5xx` are kept because they are not in the stopword set.
    """
    # \b[\w-]+\b keeps hyphenated ids; we then drop pure-punctuation tokens.
    raw = re.findall(r"[A-Za-z0-9_][A-Za-z0-9_-]*", text.lower())
    return [t for t in raw if t not in _STOPWORDS]


class BM25Index:
    """A BM25 index over chunk texts. Build once, query many times.

    Why wrap rank_bm25: we attach our (doc_id, chunk_index, text) provenance to
    each row and expose the same `search() -> list[Hit]` contract as the dense
    store, so hybrid.py and folder code treat the two retrievers uniformly.
    """

    def __init__(self, chunks: list):
        # `chunks` are chunk.Chunk objects (duck-typed: need doc_id/index/text).
        self._meta = [(c.doc_id, c.index, c.text) for c in chunks]
        # Pre-tokenize the corpus once; BM25Okapi precomputes term statistics.
        corpus_tokens = [tokenize(c.text) for c in chunks]
        if not corpus_tokens:
            raise ValueError("cannot build BM25 over an empty chunk list")
        self._bm25 = BM25Okapi(corpus_tokens)

    def search(self, query: str, k: int = 5) -> list[Hit]:
        """Return the top-`k` chunks by BM25 score for `query`.

        Scores are raw BM25 (unbounded, corpus-relative). We return them so a
        demo can show the magnitude, but downstream fusion (RRF) uses only the
        rank order — which is what makes BM25 and cosine combinable despite
        living on totally different scales.
        """
        scores = self._bm25.get_scores(tokenize(query))
        # argsort desc without numpy: enumerate + sort. Corpus is ~50 docs, so
        # this is instant and keeps the dependency surface tiny.
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        hits: list[Hit] = []
        for i in ranked[:k]:
            doc_id, chunk_index, text = self._meta[i]
            hits.append(Hit(doc_id=doc_id, chunk_index=chunk_index, score=float(scores[i]), text=text))
        return hits


if __name__ == "__main__":
    # Self-demo: show BM25 nailing a rare identifier and colliding on a token.
    from types import SimpleNamespace as C

    chunks = [
        C(doc_id="cpu_saturation", index=0, text="CPU saturation runbook: service CPU pegged at 100 percent, find hot threads"),
        C(doc_id="cpu_cooler", index=0, text="How to choose a CPU cooler: air vs liquid, socket fit, noise"),
        C(doc_id="shard_e1342", index=0, text="Error E1342 appears on shard restart; clear the WAL and replay"),
    ]
    idx = BM25Index(chunks)
    for q in ["why is my service pegging CPU", "error E1342 on shard restart"]:
        print(f"\nquery: {q!r}")
        for h in idx.search(q, k=3):
            print(f"  {h.score:6.3f}  {h.doc_id}")
