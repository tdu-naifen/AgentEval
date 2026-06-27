"""chunk.py — three chunking strategies and the trade-off each one buys.

Purpose: turn a document into retrievable chunks three ways — fixed-size,
recursive (split on progressively finer separators), and structural
(heading-aware) — with configurable size and overlap.

Interview concept: *chunking is a retrieval-quality knob, not a detail.* Chunk
too small and you fragment context (a chunk loses the heading that explains it);
too large and you dilute the signal and pay more tokens. The strategy matters as
much as the size: splitting on document structure keeps a section's meaning
intact, which is exactly what dense retrieval needs.

Where it sits in the loop: this is the Ingest step. Everything downstream
(Retrieve quality, Reason faithfulness) inherits whatever boundaries we draw
here, so it is the first lever folder 01's chunking ablation sweeps.

Maps to spec §3.3 / §4 (01_rag_pipeline chunking ablation) and the §2 loop.

Units note: sizes are measured in TOKENS via tiktoken, not characters, because
token budgets are what actually cost money and fill context windows. We reuse
the already-installed `tiktoken` (env table, spec §2).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import tiktoken

# One shared encoder. cl100k_base is the modern BPE used by recent OpenAI models;
# it is a reasonable, fast, offline proxy for "how many tokens is this" even
# though copilot's own tokenizer may differ slightly — we only need consistency.
_ENC = tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str) -> int:
    """Token count for `text` under the shared encoder. Used for size budgets."""
    return len(_ENC.encode(text))


@dataclass
class Chunk:
    """One retrievable unit plus the provenance needed to cite/trace it.

    `doc_id` + `index` let retrieval point back at the source document and
    position; `heading` (when known) is kept so a generation step can show the
    section a fact came from — provenance is a Validate/Surface concern.
    """

    doc_id: str
    index: int  # position of this chunk within its document (0-based)
    text: str
    heading: str | None = None

    @property
    def n_tokens(self) -> int:
        return count_tokens(self.text)


def _encode(text: str) -> list[int]:
    return _ENC.encode(text)


def _decode(tokens: list[int]) -> str:
    return _ENC.decode(tokens)


def fixed_size_chunks(
    text: str, doc_id: str, *, size: int = 200, overlap: int = 40
) -> list[Chunk]:
    """Split into fixed token windows with overlap. The simplest baseline.

    WHY overlap: a fact that straddles a hard boundary would otherwise be
    cut in half and retrievable by neither chunk; overlapping windows keep
    boundary-spanning context in at least one chunk. The cost is duplication
    (more chunks, more tokens) — the classic precision/coverage trade-off this
    function exists to make visible.

    Trade-off demonstrated: predictable, content-blind cuts. Fast and uniform,
    but it will happily slice through the middle of a sentence or table.
    """
    if size <= 0:
        raise ValueError("size must be > 0")
    if overlap >= size:
        raise ValueError("overlap must be < size (else the window never advances)")

    tokens = _encode(text)
    chunks: list[Chunk] = []
    step = size - overlap  # how far the window slides each time
    for i, start in enumerate(range(0, max(1, len(tokens)), step)):
        window = tokens[start : start + size]
        if not window:
            break
        chunks.append(Chunk(doc_id=doc_id, index=i, text=_decode(window).strip()))
        if start + size >= len(tokens):
            break  # last window reached the end; stop (avoid trailing dupes)
    return chunks


# Separators tried in order: paragraph -> line -> sentence -> word. Recursive
# splitting prefers the *coarsest* boundary that fits, so chunks break at the
# most semantically natural place available before falling back to finer cuts.
_RECURSIVE_SEPARATORS = ["\n\n", "\n", ". ", " "]


def recursive_chunks(
    text: str, doc_id: str, *, size: int = 200, overlap: int = 40
) -> list[Chunk]:
    """Greedily pack natural fragments into ~`size`-token chunks.

    Strategy: split on the coarsest separator (blank lines), then accumulate
    fragments until adding the next would exceed `size`, emitting a chunk at that
    point. If a single fragment is itself larger than `size`, recurse into it
    with a finer separator. This keeps related sentences together far better than
    fixed windows while still respecting the budget.

    Trade-off demonstrated: structure-aware packing vs the uniformity of fixed
    windows — usually better retrieval, slightly less predictable chunk sizes.
    """
    if size <= 0:
        raise ValueError("size must be > 0")

    def split_recursive(s: str, sep_idx: int) -> list[str]:
        # Base case: out of separators -> hard-cut by tokens so we never exceed
        # the budget even for separator-free blobs (e.g. a long code line).
        if sep_idx >= len(_RECURSIVE_SEPARATORS):
            toks = _encode(s)
            return [_decode(toks[i : i + size]) for i in range(0, len(toks), size)]

        sep = _RECURSIVE_SEPARATORS[sep_idx]
        pieces = [p for p in s.split(sep) if p != ""]
        out: list[str] = []
        buf = ""
        for piece in pieces:
            candidate = piece if not buf else buf + sep + piece
            if count_tokens(candidate) <= size:
                buf = candidate  # still fits: keep packing
            else:
                if buf:
                    out.append(buf)
                # The piece alone may still be too big -> recurse with finer sep.
                if count_tokens(piece) > size:
                    out.extend(split_recursive(piece, sep_idx + 1))
                    buf = ""
                else:
                    buf = piece
        if buf:
            out.append(buf)
        return out

    raw = [c.strip() for c in split_recursive(text, 0) if c.strip()]
    chunks = _apply_overlap(raw)
    return [Chunk(doc_id=doc_id, index=i, text=t) for i, t in enumerate(chunks)]


def _apply_overlap(pieces: list[str], *, sentences: int = 1) -> list[str]:
    """Prepend the tail of the previous chunk to each chunk for continuity.

    Recursive splitting yields clean boundaries; a small overlap still helps a
    query that references the end of one chunk and the start of the next. We
    overlap by whole trailing sentences (not raw tokens) to avoid re-splitting
    words — keeping the structure-aware spirit of this chunker.
    """
    if len(pieces) <= 1:
        return pieces
    out = [pieces[0]]
    for prev, cur in zip(pieces, pieces[1:]):
        tail = ". ".join(prev.split(". ")[-sentences:])
        out.append((tail + " " + cur).strip() if tail else cur)
    return out


# Markdown ATX heading like "## Title". Capturing the level lets us keep a
# section's heading attached to its body — the key idea of structural chunking.
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$", re.MULTILINE)


def structural_chunks(
    text: str, doc_id: str, *, size: int = 400, overlap: int = 0
) -> list[Chunk]:
    """Chunk on markdown headings so each section stays whole and labeled.

    WHY heading-aware: in runbooks/postmortems the heading ("## Remediation") IS
    the context that makes the body retrievable for an intent query. Cutting a
    section away from its heading is exactly how lexical "retrieval success" can
    hand reasoning a contextless fragment (the §3.3 lesson). Sections larger than
    `size` are sub-split with the recursive chunker, but each sub-chunk keeps the
    section heading as provenance.

    Trade-off demonstrated: best context preservation, but depends on the doc
    actually having structure — falls back to recursive for unstructured text.
    """
    matches = list(_HEADING_RE.finditer(text))
    if not matches:
        # No headings -> nothing structural to exploit; recursive is the honest
        # fallback rather than pretending the whole doc is one section.
        return recursive_chunks(text, doc_id, size=size, overlap=overlap)

    sections: list[tuple[str | None, str]] = []
    # Preamble before the first heading (if any) is its own headless section.
    if matches[0].start() > 0:
        preamble = text[: matches[0].start()].strip()
        if preamble:
            sections.append((None, preamble))
    for i, m in enumerate(matches):
        heading = m.group(2).strip()
        body_start = m.end()
        body_end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[body_start:body_end].strip()
        # Keep the heading text inside the chunk so retrievers can match on it.
        section_text = f"{heading}\n{body}" if body else heading
        sections.append((heading, section_text))

    chunks: list[Chunk] = []
    idx = 0
    for heading, section_text in sections:
        if count_tokens(section_text) <= size:
            chunks.append(Chunk(doc_id=doc_id, index=idx, text=section_text, heading=heading))
            idx += 1
        else:
            # Oversized section: sub-split but re-attach the heading to each part
            # so no sub-chunk loses the context that makes it findable.
            for sub in recursive_chunks(section_text, doc_id, size=size, overlap=overlap):
                chunks.append(Chunk(doc_id=doc_id, index=idx, text=sub.text, heading=heading))
                idx += 1
    return chunks


# Registry so callers (and folder 01's ablation) can pick a strategy by name.
STRATEGIES = {
    "fixed": fixed_size_chunks,
    "recursive": recursive_chunks,
    "structural": structural_chunks,
}


def chunk_document(
    text: str, doc_id: str, *, strategy: str = "structural", size: int = 400, overlap: int = 40
) -> list[Chunk]:
    """Dispatch to a named chunking strategy. The one entry point folders use.

    Default is 'structural' because our corpus is markdown runbooks where
    heading-aware chunking is the right call; folder 01 sweeps the others.
    """
    if strategy not in STRATEGIES:
        raise ValueError(f"unknown strategy {strategy!r}; choose from {list(STRATEGIES)}")
    return STRATEGIES[strategy](text, doc_id, size=size, overlap=overlap)


if __name__ == "__main__":
    # Tiny self-demo: show the three strategies on a structured sample.
    sample = (
        "# CPU Saturation Runbook\n\n"
        "Symptoms: service CPU pegged near 100%.\n\n"
        "## Diagnose\nProfile hot threads with a sampler.\n\n"
        "## Remediate\nShed load or scale out; check for a hot loop.\n"
    )
    for name in STRATEGIES:
        cs = chunk_document(sample, "demo", strategy=name, size=64, overlap=8)
        print(f"\n[{name}] {len(cs)} chunks")
        for c in cs:
            print(f"  - idx={c.index} heading={c.heading!r} ntok={c.n_tokens} :: {c.text[:50]!r}")
