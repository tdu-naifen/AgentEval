"""agent.py — the SAME task solved by an AUTONOMOUS tool-driving loop.

Purpose: answer the E1342 SRE question by letting the model decide, step by step,
which corpus tool to call next (search → inspect → read → finish) until it marks
itself done. The control flow is owned by the model, not by Python — the opposite
of pipeline.py.

Interview concept (spec §4, §3.2): *upgrade to an agent only when the task needs
dynamic next-step decisions.* The agent re-plans each turn from what it has seen so
far, which is strictly more flexible — but it spends a *variable* number of LLM
calls (one per decision), so it costs more and its behavior varies run to run. That
is the predictability/cost price folder 06 measures.

Agent path used here — the OBSERVED `ask_json` LOOP over `CorpusTools` (API.md §2 /
spec §3.2, §6 fallback). API.md flags live copilot↔MCP agent-driving as the
flaky-but-primary path; the guaranteed, observable fallback is to drive the SAME
`CorpusTools` from Python while the MODEL picks each action. We use the fallback so
the measurement always runs, and we label it as such. The autonomy that matters —
the model choosing the control flow and when to stop — is genuine either way.

Where it sits in the loop: a full Retrieve→Reason→Act→terminate pass where the
model, not the code, sequences the stages and fires the terminal `mark_done`.

Maps to spec §4 (06 agent side), §3.2 (copilot-side loop over MCP tools, observed
and traced), §6 (one-shot/observed fallback when live ACP/MCP is awkward).
"""

from __future__ import annotations

import json

from shared.mcp_tools.tools import BudgetError

from . import common
from .common import Answer, LLMMeter

# AGENT_PATH labels which agent transport actually ran, so run.py can print it
# honestly in the comparison (the spec requires we say which path was used).
AGENT_PATH = "observed ask_json loop over CorpusTools (API.md §3.2 fallback)"

# The per-step decision contract: the model returns its NEXT tool call. This is the
# ReAct "action" — one structured decision the loop executes against the tools. The
# enum constrains the model to the real tool surface so a typo can't desync the loop.
_DECISION_SCHEMA = {
    "type": "object",
    "properties": {
        "thought": {"type": "string"},
        "tool": {
            "type": "string",
            "enum": ["search_corpus", "get_doc_summary", "get_doc", "mark_done"],
        },
        # Arguments are tool-dependent; the loop reads the ones the chosen tool needs.
        "query": {"type": "string"},
        "doc_id": {"type": "string"},
        "root_cause": {"type": "string"},
        "fix_steps": {"type": "array", "items": {"type": "string"}},
        "cited_doc_ids": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["thought", "tool"],
}

# Hard ceiling on agent decisions. WHY a budget at all (spec §3.2, §4): an
# autonomous loop must provably halt; without a cap a confused agent could spend
# unbounded calls. This is also the second guardrail layer behind CorpusTools'
# own max_calls — defense in depth.
_MAX_STEPS = 6


def _system_preamble() -> str:
    """Build the standing instruction that frames the agent's job and tools.

    Kept as a function (not a constant) so the task query is always injected from
    the single source of truth in common.TASK, never re-typed.
    """
    return (
        "You are an autonomous SRE agent investigating an incident by calling tools.\n"
        f"Goal: answer this question with a cited root cause and fix — {common.TASK_QUERY}\n\n"
        "Tools you may call (one per step):\n"
        "  search_corpus(query)     -> ranked id+title+summary (cheap first look)\n"
        "  get_doc_summary(doc_id)  -> one doc's summary (still cheap)\n"
        "  get_doc(doc_id)          -> the FULL body (the expensive read)\n"
        "  mark_done(...)           -> finish: provide root_cause, fix_steps, cited_doc_ids\n\n"
        "Work step by step: search, drill into the most relevant doc(s), then mark_done. "
        "Prefer summaries before full bodies to control cost. Call mark_done as soon as "
        "you can name the root cause and the fix with citations."
    )


def run_agent(index, meter: LLMMeter, trace=None) -> Answer:
    """Let the model drive CorpusTools to the answer; return its final Answer.

    The loop is the teaching point and the mirror image of pipeline.py: each
    iteration asks the model for ONE next action (an LLM call), executes it against
    the tools, appends the observation to the running transcript, and repeats until
    the model calls mark_done or the budget is hit. The model — not the code —
    decides the sequence and the stopping point.

    Args:
        index: the shared prebuilt retriever (injected into a fresh CorpusTools so
            the agent pays no index build time; common.fresh_tools).
        meter: per-run LLM-call/token meter; its n_calls == number of decisions,
            the variable cost that distinguishes the agent from the pipeline.
        trace: optional Trace; every tool call is logged (the §3.2 "observe the
            loop" requirement).

    Returns: the Answer the model marked done with (or a best-effort partial answer
        if it exhausted its step budget — the graceful give-up path).

    Trade-off demonstrated (§7): flexibility (re-plan every step) bought with a
    VARIABLE, higher call count, higher latency, and run-to-run variance.
    """
    tools = common.fresh_tools(index, max_calls=_MAX_STEPS + 4)
    transcript: list[str] = []  # the growing observation history the model re-reads
    final: Answer | None = None

    for step in range(_MAX_STEPS):
        # Prompt = standing instructions + everything observed so far. Re-feeding
        # the transcript is what makes this an AGENT: the next decision is
        # conditioned on prior tool results, so the path adapts to what it found.
        prompt = _system_preamble()
        if transcript:
            prompt += "\n\nObservations so far:\n" + "\n".join(transcript)
        prompt += "\n\nDecide your next tool call."

        decision = meter.ask_json(prompt, _DECISION_SCHEMA)
        tool = decision["tool"]
        if trace is not None:
            # NOTE: kwarg is `step_idx`, not `step` — `step` is log_step's positional.
            trace.log_step("tool_call", tool=tool, thought=decision.get("thought", "")[:160], step_idx=step)

        # -- execute the model's chosen action against the real tool layer ------
        try:
            if tool == "search_corpus":
                q = decision.get("query") or common.TASK_QUERY
                res = tools.search_corpus(q, k=3)
                rows = res.get("results", [])
                obs = "search_corpus -> " + json.dumps([{"id": r["id"], "summary": r["summary"][:70]} for r in rows])
            elif tool == "get_doc_summary":
                res = tools.get_doc_summary(decision.get("doc_id", ""))
                obs = "get_doc_summary -> " + json.dumps({k: res.get(k) for k in ("id", "title", "summary")})
            elif tool == "get_doc":
                res = tools.get_doc(decision.get("doc_id", ""))
                # Truncate the body in the transcript so a full read doesn't blow up
                # the NEXT prompt's token cost — the progressive-disclosure economy.
                body = (res.get("body") or "")[:600]
                obs = f"get_doc({res.get('id')}) -> {res.get('title')}: {body}"
            elif tool == "mark_done":
                # The terminal predicate: the model declares completion and supplies
                # the final structured answer. This is the loop's only clean exit.
                final = Answer(
                    root_cause=decision.get("root_cause", ""),
                    fix_steps=list(decision.get("fix_steps", [])),
                    cited_doc_ids=list(decision.get("cited_doc_ids", [])),
                )
                tools.mark_done({"answer": final.root_cause})
                if trace is not None:
                    trace.log_step("validation", marked_done=True, cited=final.cited_doc_ids, steps=step + 1)
                break
            else:  # schema enum makes this unreachable, but fail safe not silent.
                obs = f"unknown tool {tool!r}"
        except BudgetError as e:
            # The tool-layer guardrail fired before the loop cap — record and stop.
            if trace is not None:
                trace.log_step("validation", budget_error=str(e)[:80], steps=step + 1)
            break

        transcript.append(obs)
    else:
        # Loop fell through without mark_done: the budget-exhaustion path. We return
        # a best-effort answer from what was observed rather than crash — graceful
        # give-up is part of safe autonomy (spec §4, folder 04).
        if trace is not None:
            trace.log_step("validation", gave_up=True, reason="step budget exhausted", steps=_MAX_STEPS)

    if final is None:
        # No clean terminal: synthesize a minimal answer so the run is still
        # gradeable. Cite whatever the agent actually read (its call log), so the
        # quality score honestly reflects the give-up.
        read_ids = [c["args"].get("doc_id") for c in tools.calls if c["tool"] == "get_doc"]
        final = Answer(root_cause="(agent did not converge)", fix_steps=[], cited_doc_ids=[i for i in read_ids if i])

    return final
