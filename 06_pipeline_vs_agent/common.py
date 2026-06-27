"""common.py — the ONE shared task plus the measurement primitives folder 06 uses.

Purpose: define the single SRE question both architectures must answer, build the
(deterministic, prebuilt) retrieval index they share, and provide the small tools
that make a head-to-head measurement fair — an LLM-call meter, a typed `Answer`,
and a golden-set grader. Keeping these here lets `pipeline.py` and `agent.py` be
read side-by-side as "the same task, two control flows".

Interview concept (spec §4, §7): *pipeline vs agent is an empirical trade-off, not
a taste.* To compare them honestly you must hold the task, the corpus, and the
retrieval infrastructure constant and vary ONLY the control flow (fixed steps vs
autonomous tool loop). This module is that constant substrate.

Where it sits in the loop: it spans Ingest/Retrieve (the shared index) and
Validate/Learn (the grader + the meter that later folders' cost/latency analysis
builds on).

Maps to spec §4 (06_pipeline_vs_agent) and §7 (cost/latency/correctness trade-off);
reuses the §3.3 retrieval stack and the §4 golden set.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from types import SimpleNamespace

# THE import convention every folder copies (API.md §1): put the repo root on the
# path and run 00_shared's __init__ so the clean `shared.*` alias exists. We do it
# here too because common.py is imported by run.py BEFORE run.py's own bootstrap
# would matter — guarding on the alias keeps it a no-op when already installed.
if "shared" not in __import__("sys").modules:
    import importlib
    import pathlib
    import sys

    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
    importlib.import_module("00_shared")

from shared.corpus.corpus import load_corpus, load_golden  # noqa: E402
from shared.llm import ask_json  # noqa: E402
from shared.mcp_tools.tools import CorpusTools  # noqa: E402
from shared.retrieval.chunk import count_tokens  # noqa: E402
from shared.retrieval.embed_light import BM25Index  # noqa: E402
from shared.retrieval.hybrid import HybridRetriever  # noqa: E402
from shared.retrieval.store import DenseStore  # noqa: E402

# --- the shared task --------------------------------------------------------

# WHY g002 (the E1342 rare-id question): it is a closed, gradeable SRE question
# whose answer needs a *cited root cause* — exactly the kind of task that BOTH a
# fixed pipeline and an autonomous agent can solve, so the comparison is about the
# architecture, not about task difficulty. Its golden row carries an
# expected_answer and the authoritative `relevant_doc_ids`, so quality is
# checkable without spending an extra LLM-judge call (economy, spec §7).
_TASK_ID = "g002"


def _load_task() -> SimpleNamespace:
    """Pull the one golden row that defines this folder's task.

    Exists so the task (query + ground-truth doc ids + reference answer) has a
    single source of truth — the committed golden set — rather than a string
    duplicated across modules that could drift from what we grade against.
    """
    row = next(g for g in load_golden() if g.id == _TASK_ID)
    return SimpleNamespace(
        query=row.query,
        relevant_doc_ids=row.relevant_doc_ids,
        expected_answer=row.expected_answer or "",
    )


TASK = _load_task()
TASK_QUERY = TASK.query  # "error E1342 on shard restart"


# --- the shared, prebuilt retrieval index -----------------------------------


def build_index() -> SimpleNamespace:
    """Build the whole-doc hybrid index ONCE, to be shared by both variants.

    WHY prebuild and share: retrieval infrastructure (embedding the corpus, the
    BM25 index) is identical for a pipeline and an agent, so timing it per-run
    would just add the same constant to both and hide the real difference — the
    number of LLM round-trips. We build it here, outside the measured region, so
    the latency we report is attributable to *control flow*, not index warm-up.

    Returns a namespace with `.hybrid` (the retriever), `.docs`, and `.by_id`.
    """
    docs = load_corpus()
    by_id = {d.id: d for d in docs}
    # One vector per document (whole-doc), matching the backbone's headline setup
    # so retrieval behaves exactly as the rest of the repo documents.
    chunks = [SimpleNamespace(doc_id=d.id, index=0, text=d.text, heading=None) for d in docs]
    hybrid = HybridRetriever(BM25Index(chunks), DenseStore.from_chunks(chunks))
    return SimpleNamespace(hybrid=hybrid, docs=docs, by_id=by_id)


def fresh_tools(index: SimpleNamespace, *, max_calls: int = 10) -> CorpusTools:
    """Hand the agent a fresh `CorpusTools` with the SHARED index injected.

    WHY fresh-but-shared: each agent run needs its own budget counter and action
    ledger (state that must reset between runs), but it must NOT re-embed the
    corpus — that would unfairly load every agent run with index build time the
    pipeline doesn't pay. So we construct a new tools object (fresh guardrail
    state) and inject the prebuilt index, making `_ensure_index` a no-op.
    """
    t = CorpusTools(max_calls=max_calls)
    # Inject the prebuilt index so the lazy builder short-circuits (it returns
    # early when `_hybrid` is already set). Fair timing > encapsulation purity.
    t._hybrid = index.hybrid
    t._docs = index.docs
    t._by_id = index.by_id
    return t


def render_doc(doc, *, max_chars: int = 600) -> str:
    """Render a doc as compact context: title + summary + a truncated body.

    Truncation is a deliberate token-cost control (spec §7): the synthesis step
    needs the gist, not every byte, and an unbounded body would make the cost
    comparison depend on document length rather than on architecture.
    """
    body = doc.body if len(doc.body) <= max_chars else doc.body[:max_chars] + " …"
    return f"[{doc.id}] {doc.title}\nsummary: {doc.summary}\n{body}"


# --- the LLM-call meter (the cost instrument) -------------------------------


@dataclass
class LLMMeter:
    """Counts LLM round-trips and (approx) tokens for ONE run — the cost probe.

    WHY count calls as the headline cost: a verified one-shot copilot turn bills
    exactly one premium request (probed on build day: usage.premiumRequests == 1),
    so "number of `ask_json` calls" IS the copilot request cost — a clean,
    transport-agnostic metric. Tokens (via tiktoken) are a secondary proxy for the
    money/latency a call carries. A fresh meter per run isolates that run's spend.

    Trade-off demonstrated: the pipeline spends a *fixed* small number of calls;
    the agent's call count is data-dependent — the core cost difference of §7.
    """

    n_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0

    def ask_json(self, prompt: str, schema: dict, **kw) -> dict:
        """Meter-wrapped `ask_json`: same contract, but records the spend.

        We count the prompt tokens before the call and approximate completion
        tokens from the validated result (we only get the parsed dict back, not
        the raw text — close enough for a cost proxy, and honest about it).
        """
        self.n_calls += 1
        self.prompt_tokens += count_tokens(prompt)
        result = ask_json(prompt, schema, **kw)
        self.completion_tokens += count_tokens(json.dumps(result))
        return result

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


# --- the answer + the grader (the quality instrument) -----------------------


@dataclass
class Answer:
    """The structured output both variants must produce: a cited root cause.

    A single shape makes the two architectures directly comparable and gradeable.
    `signature` collapses an answer to what matters for *predictability* — which
    sources it cited — so we can count how many distinct answers N runs produced.
    """

    root_cause: str = ""
    fix_steps: list[str] = field(default_factory=list)
    cited_doc_ids: list[str] = field(default_factory=list)

    @property
    def signature(self) -> tuple[str, ...]:
        """Canonical fingerprint = the sorted set of cited doc ids.

        WHY citations define the signature: two runs that cite the same sources
        reached the same evidence-backed conclusion; divergent citations are the
        clearest machine-checkable sign of an unpredictable answer.
        """
        return tuple(sorted(set(self.cited_doc_ids)))


def grade(answer: Answer) -> dict:
    """Score an Answer against the golden row — deterministic, no judge call.

    Three cheap, objective checks (the §3 "reference-based / task-verifiable"
    rungs, kept here so folder 06 stays economical and folder 03 owns LLM-judge):
      - cited_ok:  did it cite a genuinely relevant source (grounding)?
      - cause_ok:  does the root cause name the real mechanism (WAL/E1342)?
      - fix_ok:    does the fix name the real remediation (truncate + restart)?

    Returns the three booleans plus a 0..1 `score` (their mean). WHY keyword
    checks derived from the golden expected_answer: they are reproducible and
    free, so quality never adds LLM cost to the measurement (spec §7 economy).
    """
    text = (answer.root_cause + " " + " ".join(answer.fix_steps)).lower()
    cited = set(answer.cited_doc_ids)
    relevant = set(TASK.relevant_doc_ids)

    cited_ok = bool(cited & relevant)  # grounded in a real source
    # Root cause must name the WAL mechanism (the actual reason E1342 fires).
    cause_ok = "wal" in text and any(k in text for k in ("e1342", "unclean", "tail", "replay", "checkpoint"))
    # Fix must name the real remediation: truncate the WAL, then restart/quarantine.
    fix_ok = "truncate" in text and any(k in text for k in ("restart", "quarantine"))

    score = round((cited_ok + cause_ok + fix_ok) / 3.0, 3)
    return {"cited_ok": cited_ok, "cause_ok": cause_ok, "fix_ok": fix_ok, "score": score}
