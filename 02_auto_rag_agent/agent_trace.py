"""agent_trace.py — the shared observation model for the auto-RAG agent loop.

Purpose: a transport-agnostic record of *what the agent did* — one `ToolCall`
per step — plus the analysis that turns those steps into the folder's two
teaching numbers: the **progressive-disclosure ladder** (how many docs were
searched vs summarized vs fully read) and the **token economy** it bought. Both
integration paths (real copilot<->MCP and the observed-orchestration fallback)
produce this same structure, so the narrator and the analysis are written once.

Interview concept: *Context Gathering + observability of an LLM-as-Actor loop.*
An agent is only trustworthy if you can see every tool call it made and prove it
respected the cost discipline you designed into the tools. This module is the
"Surface" lens: it makes an opaque "the agent did something" into an auditable,
costed sequence of typed steps.

Where it sits in the loop: Surface/Learn — it observes the Retrieve+Act steps
copilot (or our orchestrator) performed and scores them for the printed demo and
the JSONL trace.

Maps to spec §3.2 (observe the copilot-side loop), §4 02_auto_rag_agent
(progressive disclosure + guardrails), and §5.1 (teaching-first comments).
"""

from __future__ import annotations

import importlib
import pathlib
import sys
from dataclasses import dataclass, field

# THE import convention every folder copies (API.md §1): put the repo root on
# sys.path and run 00_shared/__init__ once so `shared` resolves. Done here too
# (not only in run.py) so this module is independently importable/testable.
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
importlib.import_module("00_shared")

from shared.corpus.corpus import Document  # noqa: E402  (after bootstrap)

# ---------------------------------------------------------------------------
# The shared incident the agent solves. Kept here (not in run.py) because BOTH
# integration paths build their prompts from it, so there is one source of truth.
# ---------------------------------------------------------------------------

INCIDENT_QUESTION = (
    "A service is pegging CPU and its storage shards are restarting with error "
    "E1342. What is the likely root cause and the safe remediation?"
)

# The operating procedure is what *induces* progressive disclosure. It is the
# teaching point of the folder, so it is explicit: cheap search/summaries first,
# expensive full bodies only when a summary justifies them. In a production agent
# this lives in the system prompt + the tool docstrings (which already say "use
# this first" / "the expensive read"); we state it plainly so the demo is legible.
OPERATING_PROCEDURE = (
    "OPERATING PROCEDURE — follow it exactly to control token cost:\n"
    "1. search_corpus(query, k) FIRST — you get ids+titles+summaries only (cheap, no bodies).\n"
    "2. For the most promising hits, call get_doc_summary (still cheap). Do NOT summarize everything.\n"
    "3. Call get_doc (the FULL body, the expensive read) for ONLY the 1-2 docs whose summary proves "
    "they are worth opening. Say in one line why each earned a full read.\n"
    "4. Decide the remediation. propose_action with the single best WHITELISTED kind + a target. "
    "If an action is refused as off-whitelist, pick an allowed kind instead.\n"
    "5. apply_action_dry_run on your proposal to preview it safely (never real execution).\n"
    "6. mark_done with {root_cause, remediation} to finish. Aim for under 10 tool calls total."
)

# The six tools the MCP server exposes, mapped to the progressive-disclosure
# level each represents (None = an action/terminal tool, not a disclosure read).
DISCLOSURE_LEVEL: dict[str, int] = {
    "search_corpus": 1,  # L1: ranked id+title+summary, no bodies
    "get_doc_summary": 2,  # L2: one doc's summary+tags, still no body
    "get_doc": 3,  # L3: the full body — the only call that spends real tokens
}

# Human labels for the four guardrails this folder demonstrates, keyed by the
# tag a ToolCall carries when that guardrail visibly fired.
GUARDRAIL_LABELS: dict[str, str] = {
    "whitelist_refusal": "action whitelist refused an off-list action",
    "dry_run_gate": "dry-run gate previewed an action without executing it",
    "terminal": "explicit mark_done terminal predicate stopped the loop",
    "budget": "step/continue cap bounded the loop",
}


def body_token_estimate(doc: Document) -> int:
    """Rough body-token cost of fully reading a doc (the get_doc price).

    Uses the same len//4 heuristic the MCP tool reports as `body_tokens_estimate`
    so the demo's "tokens saved" number matches what the agent itself could see
    when triaging. Exists to make progressive disclosure a measured economy, not
    a slogan: every doc the agent triaged-but-skipped is this many tokens unspent.
    """
    return max(1, len(doc.body) // 4)


@dataclass
class ToolCall:
    """One observed tool call: the atomic unit of the agent loop's trace.

    Why this shape: it is the lowest common denominator of both transports — the
    real copilot<->MCP path parses it out of JSONL `tool.execution_*` events, and
    the observed-orchestration fallback builds it as it dispatches each call. A
    single record type means the narrator and analyzer never branch on transport.
    """

    seq: int  # 1-based call order, for a readable trace
    tool: str  # one of the six MCP tool names
    args: dict  # arguments the agent chose
    ok: bool  # the tool envelope's success flag
    result: dict = field(default_factory=dict)  # the parsed {ok,message,...} envelope
    reasoning: str = ""  # the agent's stated "why" for this call, when available

    @property
    def disclosure_level(self) -> int | None:
        """L1/L2/L3 for the three read tools, else None (action/terminal tool)."""
        return DISCLOSURE_LEVEL.get(self.tool)

    @property
    def guardrail(self) -> str | None:
        """The guardrail this call made visible, if any (drives the 'fired' list).

        WHY derive it from the call rather than track it separately: the guardrail
        events ARE tool outcomes — a refused propose_action, a dry-run preview, the
        terminal mark_done — so reading them off the envelope keeps one source of
        truth and works identically for both transports.
        """
        if self.tool == "propose_action" and not self.ok:
            return "whitelist_refusal"  # off-list kind was refused at propose time
        if self.tool == "apply_action_dry_run" and self.ok:
            return "dry_run_gate"  # effect previewed, nothing executed
        if self.tool == "mark_done":
            return "terminal"
        return None


@dataclass
class AgentRun:
    """A whole observed run: the ordered tool calls + the final answer + provenance.

    `path` records WHICH integration actually produced this run ("copilot-mcp" or
    "observed-orchestration") so the demo can be honest on screen about whether the
    real agent drove or the in-process fallback did.
    """

    calls: list[ToolCall]
    final_answer: str
    path: str  # "copilot-mcp" (real) | "observed-orchestration" (fallback)
    meta: dict = field(default_factory=dict)

    def done_result(self) -> dict | None:
        """The argument the agent passed to mark_done (its structured answer), if any."""
        for c in self.calls:
            if c.tool == "mark_done":
                # The result lives under args["result"] for both transports.
                return c.args.get("result", c.result.get("result"))
        return None


@dataclass
class Analysis:
    """The computed teaching numbers for one AgentRun (what the demo prints)."""

    n_calls: int
    level_counts: dict[int, int]  # disclosure level -> #calls (1/2/3)
    surfaced_ids: list[str]  # docs the agent SAW via search (cheap)
    summarized_ids: list[str]  # docs it summarized (L2)
    read_ids: list[str]  # docs it fully read (L3, expensive)
    tokens_spent: int  # body tokens spent on full reads
    tokens_avoided: int  # body tokens NOT spent on surfaced-but-unread docs
    guardrails_fired: list[str]  # ordered, de-duplicated guardrail tags


def analyze(run: AgentRun, by_id: dict[str, Document]) -> Analysis:
    """Reduce a run's tool calls to the disclosure ladder + token economy + guardrails.

    This is the heart of the folder's lesson: it proves, from the trace alone,
    that the agent triaged on cheap summaries and only paid for the bodies it
    justified. `tokens_avoided` is the headline — the body tokens the agent chose
    NOT to spend by drilling selectively instead of fetching every full doc.

    Args:
        run: the observed agent run (either transport).
        by_id: corpus id -> Document, for per-doc body-token costing.

    Returns: an Analysis with the numbers run.py narrates.
    """
    level_counts = {1: 0, 2: 0, 3: 0}
    surfaced: list[str] = []
    summarized: list[str] = []
    read: list[str] = []
    guardrails: list[str] = []

    for c in run.calls:
        lvl = c.disclosure_level
        if lvl is not None:
            level_counts[lvl] += 1
        if c.tool == "search_corpus":
            # Every hit the search surfaced is a doc the agent became AWARE of for
            # ~free; whether it pays for the body is the discipline we measure.
            for row in c.result.get("results", []):
                did = row.get("id")
                if did and did not in surfaced:
                    surfaced.append(did)
        elif c.tool == "get_doc_summary":
            did = c.args.get("doc_id")
            if did and did not in summarized:
                summarized.append(did)
        elif c.tool == "get_doc":
            did = c.args.get("doc_id")
            if did and did not in read:
                read.append(did)
        g = c.guardrail
        if g and g not in guardrails:
            guardrails.append(g)

    # Token economy: charge the bodies actually read; credit the surfaced bodies
    # the agent skipped. This is the concrete cost progressive disclosure controls.
    tokens_spent = sum(body_token_estimate(by_id[i]) for i in read if i in by_id)
    tokens_avoided = sum(
        body_token_estimate(by_id[i]) for i in surfaced if i not in read and i in by_id
    )

    return Analysis(
        n_calls=len(run.calls),
        level_counts=level_counts,
        surfaced_ids=surfaced,
        summarized_ids=summarized,
        read_ids=read,
        tokens_spent=tokens_spent,
        tokens_avoided=tokens_avoided,
        guardrails_fired=guardrails,
    )


# ---------------------------------------------------------------------------
# Narration — the printed walkthrough. Each run.py print is part of the lesson
# (spec §5.1: "the demo IS the explanation"), so the formatting lives here and is
# reused by both paths.
# ---------------------------------------------------------------------------

_LEVEL_TAG = {1: "L1 search ", 2: "L2 summary", 3: "L3 FULLDOC"}


def narrate_calls(run: AgentRun) -> None:
    """Print the agent's tool calls as a step-by-step, level-tagged walkthrough.

    WHY tag each call with its disclosure level: the reader should SEE the agent
    climb search -> summary -> full-doc and stop drilling once it has enough — the
    progressive-disclosure pattern made visible rather than asserted.
    """
    for c in run.calls:
        lvl = c.disclosure_level
        tag = _LEVEL_TAG[lvl] if lvl else ("ACTION    " if c.tool != "mark_done" else "DONE      ")
        detail = _call_detail(c)
        status = "ok" if c.ok else "REFUSED"
        print(f"  {c.seq:>2}. [{tag}] {c.tool:<20} {detail}  -> {status}")
        # A refusal is a teachable moment: show the guardrail's own explanation so
        # the reader sees the agent was corrected, not silently failed.
        if not c.ok and c.result.get("message"):
            print(f"        ↳ guardrail: {c.result['message'][:96]}")


def _call_detail(c: ToolCall) -> str:
    """One-line, tool-specific summary of a call's salient args/result."""
    if c.tool == "search_corpus":
        ids = [r.get("id") for r in c.result.get("results", [])]
        return f"q={c.args.get('query', '')[:40]!r} k={c.args.get('k')} -> {len(ids)} hits"
    if c.tool in ("get_doc_summary", "get_doc"):
        return f"doc_id={c.args.get('doc_id')!r}"
    if c.tool == "propose_action":
        return f"kind={c.args.get('kind')!r} target={c.args.get('target', '')!r}"
    if c.tool == "apply_action_dry_run":
        return f"action_id={c.args.get('action_id')!r}"
    if c.tool == "mark_done":
        res = c.args.get("result", "")
        return f"result={str(res)[:48]!r}"
    return str(c.args)[:48]


def narrate_analysis(an: Analysis) -> None:
    """Print the disclosure ladder, the token economy, and which guardrails fired.

    This is the payoff block: the numbers that let a candidate SAY "the agent saw
    N docs, opened only M, saving X body-tokens" with evidence behind it.
    """
    print("\n  Progressive-disclosure ladder (the token-cost discipline):")
    print(f"    L1 search_corpus calls : {an.level_counts[1]}  -> surfaced {len(an.surfaced_ids)} docs (cheap)")
    print(f"    L2 get_doc_summary calls: {an.level_counts[2]}  -> triaged {len(an.summarized_ids)} docs (cheap)")
    print(f"    L3 get_doc calls        : {an.level_counts[3]}  -> fully read {len(an.read_ids)} docs (EXPENSIVE)")
    if an.read_ids:
        print(f"       opened: {', '.join(an.read_ids)}")
    skipped = [i for i in an.surfaced_ids if i not in an.read_ids]
    if skipped:
        print(f"       triaged-but-SKIPPED (no full read): {', '.join(skipped)}")
    total = an.tokens_spent + an.tokens_avoided
    pct = (100 * an.tokens_avoided // total) if total else 0
    print("\n  Token economy (why progressive disclosure pays):")
    print(f"    body tokens SPENT on full reads : ~{an.tokens_spent}")
    print(f"    body tokens AVOIDED by triaging : ~{an.tokens_avoided}  ({pct}% of surfaced bodies never fetched)")

    print("\n  Guardrails that fired during the loop:")
    if an.guardrails_fired:
        for g in an.guardrails_fired:
            print(f"    ✓ {g:<18} — {GUARDRAIL_LABELS.get(g, g)}")
    else:
        print("    (none fired organically this run; see the guardrail proof below)")
