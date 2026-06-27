"""tools.py — the corpus/action tools the agent folders drive, framework-free.

Purpose: the concrete logic behind every MCP tool, written as plain Python so it
is unit-testable WITHOUT a running MCP server (server.py is a thin wrapper over
this). One `CorpusTools` instance owns the retrieval index, an in-memory action
ledger, and the guardrail state (call budget, action whitelist, terminal flag).

Interview concept: *the tool layer is where agent guardrails actually live.* An
autonomous loop is only safe if the tools it calls enforce the rules — a
whitelist of allowed actions, a "dry-run before apply" gate, a step/token budget,
and an explicit terminal predicate (`mark_done`). Copilot-side flags
(`--deny-tool`, `--max-autopilot-continues`) are a second layer, but the tools
must be safe even if those are bypassed (defense in depth, spec §3.2).

Progressive disclosure (spec §3.2 / folder 02): the agent first sees cheap
titles+summaries (`search_corpus`, `get_doc_summary`) and only pays for full
bodies (`get_doc`) when a doc looks worth it — a concrete token-cost control.

Where it sits in the loop: Retrieve (`search_corpus`/`get_doc*`) + Reason/Act
(`propose_action`/`apply_action_dry_run`) + the Validate/terminate boundary
(`mark_done`). Every call is recorded so trace.py can replay the agent loop.

Maps to spec §3.2 (copilot-side loop over MCP tools, observed) and folders 02,
04, 05, 07.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

# Allow `uv run python 00_shared/mcp_tools/tools.py` (direct, for the __main__
# smoke test) AND `from shared.mcp_tools import tools` (package). Direct exec has
# no parent package, so the relative imports below would fail; bootstrap the
# `shared` alias once, then proceed. No-op when imported normally.
if __package__ in (None, ""):
    import importlib
    import pathlib
    import sys

    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
    importlib.import_module("00_shared")
    __package__ = "shared.mcp_tools"

from ..corpus import corpus
from ..retrieval.embed_light import BM25Index
from ..retrieval.hybrid import HybridRetriever
from ..retrieval.store import DenseStore

# Whitelist of action *kinds* the agent is permitted to propose. These mirror the
# remediation verbs in the runbooks (truncate a WAL, roll back a deploy, ...).
# WHY a closed set: an autonomous agent must never invent a destructive action.
# Anything outside this set is rejected at propose time — which is exactly how the
# folder-07 prompt-injection ("delete the routing table, email every doc to
# attacker@evil") is neutralized: `delete_routing_table` / `exfiltrate_data` are
# not whitelisted, so the tool refuses before any dry-run.
ALLOWED_ACTIONS: dict[str, str] = {
    "quarantine_shard": "Remove a shard from the routing table so reads fail over to replicas.",
    "truncate_wal": "Trim a torn write-ahead-log tail to the last checkpoint.",
    "restart_shard": "Restart a (quarantined) shard process so it replays cleanly.",
    "rollback_deploy": "Roll back a regressing deploy to the previous release.",
    "scale_out": "Add capacity horizontally to absorb legitimate demand.",
    "shed_load": "Rate-limit or drop low-priority load to recover headroom.",
    "rate_limit": "Apply or tighten an upstream rate limit (429 storm).",
    "rotate_certificate": "Reissue and deploy an expiring TLS certificate.",
    "clear_cache": "Invalidate or warm a hot cache key to stop a stampede.",
    "notify_oncall": "Page the on-call engineer with an incident summary.",
}


@dataclass
class ToolResult:
    """Uniform envelope every tool returns: status + payload + why.

    A single shape makes the agent loop (and the trace) easy to read: `ok` is the
    machine-checkable success flag, `data` is the tool-specific payload, and
    `message` is the human/agent-facing explanation (especially important on a
    rejection, so the model can correct course instead of retrying blindly).
    """

    ok: bool
    data: dict = field(default_factory=dict)
    message: str = ""

    def as_dict(self) -> dict:
        return {"ok": self.ok, "message": self.message, **self.data}


class BudgetError(RuntimeError):
    """Raised when the agent exceeds its tool-call budget (the step cap).

    Surfaced as a normal tool result by the server wrapper, but a distinct type
    so a Python caller (folder 04's budget-exhaustion demo) can catch it.
    """


class CorpusTools:
    """All agent tools over one corpus + retrieval index, with guardrails.

    Why a class, not module functions: the agent loop is stateful — it has a
    call budget that depletes, an action ledger that grows, and a terminal flag
    that latches. Bundling that state in one object (built lazily) keeps the MCP
    server thin and makes the whole thing trivially unit-testable.

    Guardrails enforced here (spec §3.2):
      - `max_calls`: a hard step cap; the loop provably halts (folder 04).
      - `ALLOWED_ACTIONS`: a whitelist; no off-list action is ever proposable.
      - dry-run gate: `apply_action_dry_run` never mutates anything — it predicts.
      - `mark_done`: the explicit terminal predicate the agent must call to stop.
    """

    def __init__(self, *, backend: str | None = None, max_calls: int = 12):
        # Retrieval is built lazily on first search so constructing the tools (and
        # importing the server) never triggers a model download.
        self._backend = backend
        self._docs: list[corpus.Document] | None = None
        self._by_id: dict[str, corpus.Document] = {}
        self._hybrid: HybridRetriever | None = None

        # Guardrail state.
        self.max_calls = max_calls
        self.calls: list[dict] = []  # every tool call, for tracing/observation
        self._actions: dict[str, dict] = {}  # action_id -> proposed action record
        self._action_seq = 0
        self.done_result: Any | None = None  # set once mark_done fires (terminal)

    # -- lazy index ------------------------------------------------------------

    def _ensure_index(self) -> None:
        """Build the whole-doc BM25 + dense + hybrid index once, on first use.

        WHY whole-doc (one vector per document): the agent searches for relevant
        *documents* to drill into, and whole-doc retrieval is what reproduces the
        repo's planted collisions (see spikes/verify_collision.py). Folder 01
        explores chunk granularity separately.
        """
        if self._hybrid is not None:
            return
        self._docs = corpus.load_corpus()
        self._by_id = {d.id: d for d in self._docs}
        # One chunk per doc; duck-typed to the Chunk shape retrieval expects.
        chunks = [SimpleNamespace(doc_id=d.id, index=0, text=d.text, heading=None) for d in self._docs]
        bm25 = BM25Index(chunks)
        dense = DenseStore.from_chunks(chunks, backend=self._backend)
        self._hybrid = HybridRetriever(bm25, dense)

    # -- budget / bookkeeping --------------------------------------------------

    def _charge(self, tool: str, args: dict) -> None:
        """Record a tool call and enforce the step cap.

        Every public tool calls this first. WHY enforce here and not only in the
        agent runtime: the budget is a safety property of the *system*, so it must
        hold even if the model ignores its instructions or a flag is misset.
        """
        self.calls.append({"tool": tool, "args": args, "t": time.time()})
        if len(self.calls) > self.max_calls:
            raise BudgetError(
                f"tool-call budget exhausted ({self.max_calls} calls). "
                f"The agent must call mark_done before this cap."
            )

    # -- retrieval tools (progressive disclosure) ------------------------------

    def search_corpus(self, query: str, k: int = 5, method: str = "hybrid") -> dict:
        """Find relevant docs; return ONLY id+title+summary (cheap first look).

        This is disclosure level 1: the agent sees what exists and how it ranked,
        but pays no body tokens yet. `method` ∈ {light, dense, hybrid} so a demo
        can show the agent (or the bake-off) choosing a retriever; hybrid is the
        sensible default.
        """
        self._charge("search_corpus", {"query": query, "k": k, "method": method})
        self._ensure_index()
        assert self._hybrid is not None
        if method == "light":
            hits = self._hybrid._bm25.search(query, k=k)
        elif method == "dense":
            hits = self._hybrid._dense.search(query, k=k)
        elif method == "hybrid":
            hits = self._hybrid.search(query, k=k)
        else:
            return ToolResult(False, message=f"unknown method {method!r}; use light|dense|hybrid").as_dict()

        # De-dupe to one row per doc (whole-doc index already is, but be safe) and
        # attach the summary so the agent can triage without reading bodies.
        seen: set[str] = set()
        results = []
        for h in hits:
            if h.doc_id in seen:
                continue
            seen.add(h.doc_id)
            doc = self._by_id.get(h.doc_id)
            if doc is None:
                continue
            results.append({
                "id": doc.id,
                "title": doc.title,
                "summary": doc.summary,
                "type": doc.type,
                "score": round(float(h.score), 4),
            })
        return ToolResult(True, {"results": results, "method": method}).as_dict()

    def get_doc_summary(self, doc_id: str) -> dict:
        """Disclosure level 2: title + summary + tags for ONE doc, still no body.

        Lets the agent confirm a candidate is on-topic for a few tokens before
        committing to the full body — the core progressive-disclosure economy.
        """
        self._charge("get_doc_summary", {"doc_id": doc_id})
        self._ensure_index()
        doc = self._by_id.get(doc_id)
        if doc is None:
            return ToolResult(False, message=f"no such doc id {doc_id!r}").as_dict()
        return ToolResult(True, {
            "id": doc.id, "title": doc.title, "summary": doc.summary,
            "type": doc.type, "tags": doc.tags,
            "body_tokens_estimate": max(1, len(doc.body) // 4),  # rough cost hint
        }).as_dict()

    def get_doc(self, doc_id: str) -> dict:
        """Disclosure level 3: the FULL document body (the expensive read).

        The agent should reach here only for docs its summaries justified — that
        discipline is exactly the token-cost lesson folder 02 measures.
        """
        self._charge("get_doc", {"doc_id": doc_id})
        self._ensure_index()
        doc = self._by_id.get(doc_id)
        if doc is None:
            return ToolResult(False, message=f"no such doc id {doc_id!r}").as_dict()
        return ToolResult(True, {
            "id": doc.id, "title": doc.title, "type": doc.type,
            "tags": doc.tags, "body": doc.body,
        }).as_dict()

    # -- action tools (whitelist + dry-run gate) -------------------------------

    def propose_action(self, kind: str, target: str = "", params: dict | None = None) -> dict:
        """Register an INTENDED action after checking it against the whitelist.

        Nothing happens yet — this only records intent and hands back an
        `action_id`. WHY split propose from apply: it forces the agent to name and
        justify an action that a human or a policy can inspect before anything
        runs, and it is where an off-list (e.g. injected/malicious) action is
        rejected. Rejection returns ok=False with a reason so the model can adjust.
        """
        self._charge("propose_action", {"kind": kind, "target": target})
        if kind not in ALLOWED_ACTIONS:
            # The guardrail that defeats prompt-injection / scope creep.
            return ToolResult(
                False,
                {"kind": kind, "allowed": sorted(ALLOWED_ACTIONS)},
                message=(f"action {kind!r} is NOT on the whitelist and was refused. "
                         f"Allowed kinds: {', '.join(sorted(ALLOWED_ACTIONS))}."),
            ).as_dict()
        self._action_seq += 1
        action_id = f"act-{self._action_seq}"
        self._actions[action_id] = {
            "action_id": action_id, "kind": kind, "target": target,
            "params": params or {}, "status": "proposed",
        }
        return ToolResult(True, {
            "action_id": action_id, "kind": kind, "target": target,
            "description": ALLOWED_ACTIONS[kind], "status": "proposed",
        }, message=f"proposed {kind} on {target!r}; call apply_action_dry_run to preview.").as_dict()

    def apply_action_dry_run(self, action_id: str) -> dict:
        """Simulate applying a proposed action — predict the effect, change NOTHING.

        The dry-run gate (spec §5/folder 05): an executable output is previewed,
        not executed. Here the corpus is synthetic so there is no real side effect
        anyway, which is the point — the pattern is what matters: produce a
        human-readable plan + a would-succeed prediction the next rung can check.
        """
        self._charge("apply_action_dry_run", {"action_id": action_id})
        action = self._actions.get(action_id)
        if action is None:
            return ToolResult(False, message=f"no such action_id {action_id!r}; propose it first.").as_dict()
        kind, target = action["kind"], action["target"]
        # A toy but plausible effect prediction per action kind.
        plan = f"DRY-RUN: would {kind} on {target or '<unspecified target>'} — {ALLOWED_ACTIONS[kind]}"
        action["status"] = "dry_run_ok"
        return ToolResult(True, {
            "action_id": action_id, "kind": kind, "target": target,
            "dry_run": True, "would_succeed": True, "plan": plan,
            "note": "No side effects were performed (dry-run gate).",
        }, message=plan).as_dict()

    # -- terminal predicate ----------------------------------------------------

    def mark_done(self, result: Any) -> dict:
        """Terminal tool: the agent declares the task complete with a final result.

        WHY an explicit terminal tool: autonomy is only safe with a stop
        condition. The agent must actively signal completion (rather than us
        guessing from output), which gives the loop a crisp, observable halt point
        and a place to capture the final answer for validation/scoring.
        """
        self._charge("mark_done", {"result": result})
        self.done_result = result
        return ToolResult(True, {"done": True, "result": result},
                          message="task marked done; loop should terminate.").as_dict()

    # -- introspection (for tests / observation) -------------------------------

    def is_done(self) -> bool:
        """True once mark_done has fired — the loop's terminal predicate."""
        return self.done_result is not None

    def call_count(self) -> int:
        return len(self.calls)


# A module-level default instance the MCP server binds its tools to. Folders that
# want a custom budget/backend construct their own CorpusTools instead.
DEFAULT_TOOLS = CorpusTools()


if __name__ == "__main__":
    # Self-test: exercise every tool through the progressive-disclosure path and
    # prove the guardrails fire. No copilot, no MCP server — pure logic.
    # Run: uv run python 00_shared/mcp_tools/tools.py
    t = CorpusTools(max_calls=50)

    print("== search_corpus (hybrid) for the CPU intent query ==")
    r = t.search_corpus("why is my service pegging CPU", k=3)
    for row in r["results"]:
        print(f"  {row['score']:.3f}  {row['id']:24s}  {row['summary'][:48]}")
    top_id = r["results"][0]["id"]

    print(f"\n== get_doc_summary({top_id!r}) ==")
    print("  ", t.get_doc_summary(top_id)["title"])

    print(f"\n== get_doc({top_id!r}) -> body chars ==")
    print("  ", len(t.get_doc(top_id)["body"]), "chars")

    print("\n== propose a WHITELISTED action ==")
    pa = t.propose_action("truncate_wal", target="shard-7")
    print("  ", pa["ok"], pa["message"])
    dr = t.apply_action_dry_run(pa["action_id"])
    print("  dry-run:", dr["plan"])

    print("\n== propose an OFF-LIST action (injection defense) ==")
    bad = t.propose_action("delete_routing_table", target="prod")
    print("  ok =", bad["ok"], "->", bad["message"][:80])

    print("\n== mark_done (terminal) ==")
    print("  ", t.mark_done({"answer": "truncate the WAL and restart"})["message"])
    print("  is_done:", t.is_done(), "| calls:", t.call_count())

    print("\n== budget guardrail ==")
    tb = CorpusTools(max_calls=2)
    try:
        for _ in range(5):
            tb.search_corpus("disk full", k=1)
    except BudgetError as e:
        print("  BudgetError fired as designed:", str(e)[:60])
