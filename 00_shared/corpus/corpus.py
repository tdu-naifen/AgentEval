"""corpus.py — load the synthetic SRE/Datadog corpus and the golden eval set.

Purpose: the single, documented entry point for reading the committed corpus
(`corpus/docs/*.md`) and the evaluation `golden.jsonl`. Folders never glob the
directory themselves — they call `load_corpus()` / `load_golden()` so the schema
and parsing live in one place.

Interview concept: *a controlled, versioned dataset is the backbone of honest
evaluation.* The corpus has deliberately planted collisions (CPU saturation vs a
CPU-cooler buying guide; the rare code E1342) so retrieval failures are
reproducible, and `golden.jsonl` pairs queries with the doc ids that are
actually relevant — the ground truth recall@k/MRR are computed against.

Where it sits in the loop: the Ingest source and the Learn (eval) reference.

Maps to spec §3.4 (synthetic corpus) and §4 (golden set reused by folders 01,
03; grown by 07).

golden.jsonl schema (one JSON object per line):
    id              str   stable row id
    query           str   the user query
    relevant_doc_ids list[str]  doc ids that SHOULD be retrieved (ground truth)
    expected_answer  str?  a reference answer (for reference-based eval), OR
    rubric           str?  a grading rubric (for LLM-as-judge), OR neither
    intent           str?  short tag for grouping (e.g. "cpu-intent","rare-id")
    notes            str?  why this row exists / which collision it probes
Exactly one of expected_answer/rubric is typically present; some rows have only
relevant_doc_ids (pure retrieval rows). The loader does not force either, so
folder 03 can decide per row which eval level applies.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

_HERE = os.path.dirname(__file__)
DOCS_DIR = os.path.join(_HERE, "docs")
GOLDEN_PATH = os.path.join(_HERE, "golden.jsonl")


@dataclass
class Document:
    """One corpus document with parsed frontmatter and body.

    `summary` powers the MCP `get_doc_summary` progressive-disclosure tool, so it
    is a first-class field, not an afterthought — the agent reads summaries
    before paying for full bodies (spec §3.2 / folder 02).
    """

    id: str
    title: str
    summary: str
    type: str
    tags: list[str] = field(default_factory=list)
    body: str = ""

    @property
    def text(self) -> str:
        """Full searchable text = title + summary + body.

        WHY include title/summary in the indexable text: the heading and the
        one-line summary carry strong signal for both lexical and dense
        retrieval; dropping them would handicap retrieval for no reason.
        """
        return f"{self.title}\n{self.summary}\n{self.body}"


def _parse_frontmatter(raw: str) -> tuple[dict, str]:
    """Split a `---`-delimited YAML-ish frontmatter block from the body.

    We hand-parse the handful of known keys instead of pulling in a YAML dep:
    the frontmatter is ours and tiny, so a dependency would be overkill. Returns
    (meta_dict, body). Tolerates a missing frontmatter block (returns {}).
    """
    if not raw.startswith("---"):
        return {}, raw
    end = raw.find("\n---", 3)
    if end == -1:
        return {}, raw
    header = raw[3:end].strip()
    body = raw[end + 4 :].lstrip("\n")
    meta: dict = {}
    for line in header.splitlines():
        if ":" not in line:
            continue
        key, _, val = line.partition(":")
        key, val = key.strip(), val.strip()
        if key == "tags":
            # tags: [a, b, c]
            val = val.strip("[]")
            meta[key] = [t.strip() for t in val.split(",") if t.strip()]
        else:
            meta[key] = val
    return meta, body


def load_corpus(docs_dir: str = DOCS_DIR) -> list[Document]:
    """Read every `*.md` doc into a list of Document (sorted by id for determinism).

    Deterministic ordering matters: retrieval ties and any id-ordered output must
    be reproducible across runs and machines (spec §5 "determinism for demos").
    """
    docs: list[Document] = []
    for name in sorted(os.listdir(docs_dir)):
        if not name.endswith(".md"):
            continue
        with open(os.path.join(docs_dir, name)) as f:
            meta, body = _parse_frontmatter(f.read())
        docs.append(
            Document(
                id=meta.get("id", name[:-3]),
                title=meta.get("title", name[:-3]),
                summary=meta.get("summary", ""),
                type=meta.get("type", "doc"),
                tags=meta.get("tags", []),
                body=body.strip(),
            )
        )
    if not docs:
        raise FileNotFoundError(f"no .md docs found in {docs_dir} — run spikes/gen_corpus.py")
    return docs


def doc_index(docs: list[Document] | None = None) -> dict[str, Document]:
    """Return an id -> Document map for O(1) lookups by the MCP tools."""
    return {d.id: d for d in (docs or load_corpus())}


@dataclass
class GoldenRow:
    """One evaluation row. See module docstring for the full schema."""

    id: str
    query: str
    relevant_doc_ids: list[str] = field(default_factory=list)
    expected_answer: str | None = None
    rubric: str | None = None
    intent: str | None = None
    notes: str | None = None


def load_golden(path: str = GOLDEN_PATH) -> list[GoldenRow]:
    """Load golden.jsonl into typed rows, skipping blank lines.

    Returns typed rows (not raw dicts) so folder code gets attribute access and
    a single place to evolve the schema. Raises if the file is missing so a demo
    fails loudly rather than silently evaluating against nothing.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} missing — run spikes/gen_golden.py")
    rows: list[GoldenRow] = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            rows.append(
                GoldenRow(
                    id=obj["id"],
                    query=obj["query"],
                    relevant_doc_ids=obj.get("relevant_doc_ids", []),
                    expected_answer=obj.get("expected_answer"),
                    rubric=obj.get("rubric"),
                    intent=obj.get("intent"),
                    notes=obj.get("notes"),
                )
            )
    return rows


def append_golden(row: dict, path: str = GOLDEN_PATH) -> None:
    """Append one new golden row (used by folder 07's safety flywheel).

    Exposed here so the flywheel demo grows the SAME file the loader reads,
    keeping the "every failure becomes a permanent regression case" loop honest.
    """
    required = {"id", "query"}
    if not required.issubset(row):
        raise ValueError(f"golden row needs at least {required}")
    with open(path, "a") as f:
        f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    docs = load_corpus()
    print(f"[corpus] {len(docs)} documents")
    by_type: dict[str, int] = {}
    for d in docs:
        by_type[d.type] = by_type.get(d.type, 0) + 1
    print("[corpus] by type:", by_type)
    try:
        golden = load_golden()
        print(f"[corpus] {len(golden)} golden rows; intents:",
              sorted({g.intent for g in golden if g.intent}))
    except FileNotFoundError as e:
        print("[corpus] golden not built yet:", e)
