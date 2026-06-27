"""observed_agent.py — FALLBACK path: an in-process, observed agent loop.

Purpose: a guaranteed-runnable demo of the SAME agent — same six tools, same
guardrails, same progressive-disclosure trace — when the real copilot<->MCP path
is unavailable. Here OUR code runs a small ReAct loop: at each step we ask the
LLM facade (`shared.llm.ask_json`) for the next tool decision and execute it
against `CorpusTools` directly (no MCP server, no copilot tool-calling), tracing
each call into the same ToolCall structure the primary path produces.

Interview concept: *the same LLM-as-Actor loop, made fully deterministic and
observable.* This is the honest, always-works baseline the spec demands ("a
runnable, honest demo beats a broken 'pure' one"). It also doubles as a teaching
contrast: you can hand-drive an agent loop in Python (this) OR let the model
drive it copilot-side (the primary path) — folder 06 measures that very trade-off.

Where it sits in the loop: Reason (LLM picks the next tool) + Act (CorpusTools)
+ Surface (we trace). Guardrails are the SAME CorpusTools guardrails the MCP
server wraps, because both call the identical tool logic (spec §3.2 defense in
depth: the tool layer is safe regardless of who drives the loop).

Maps to spec §4 02_auto_rag_agent (fallback that keeps progressive disclosure +
guardrails) and §3.1 (ask_json as the structured-Reason door).
"""

from __future__ import annotations

import importlib
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
importlib.import_module("00_shared")

from shared.llm import ask_json  # noqa: E402
from shared.mcp_tools.tools import BudgetError, CorpusTools  # noqa: E402

from agent_trace import (  # noqa: E402
    INCIDENT_QUESTION,
    OPERATING_PROCEDURE,
    AgentRun,
    ToolCall,
)

# JSON Schema the LLM's next-step decision must satisfy. Forcing structure here is
# the §3.1 lesson applied to the agent's control flow: never parse free-form "I
# will now call X" prose — demand a typed action the loop can dispatch safely.
_DECISION_SCHEMA = {
    "type": "object",
    "properties": {
        "reasoning": {"type": "string"},  # one line: WHY this tool now
        "tool": {
            "type": "string",
            "enum": ["search_corpus", "get_doc_summary", "get_doc",
                     "propose_action", "apply_action_dry_run", "mark_done"],
        },
        "args": {"type": "object"},  # tool-specific arguments
    },
    "required": ["reasoning", "tool", "args"],
}


def _dispatch(tools: CorpusTools, tool: str, args: dict) -> dict:
    """Execute one decided tool against CorpusTools and return its envelope.

    WHY route through CorpusTools (not a reimplementation): it is the EXACT logic
    the MCP server wraps, so the fallback inherits the same whitelist, dry-run
    gate, budget, and terminal predicate. The guardrail lesson holds on both paths
    because there is one tool layer.
    """
    if tool == "search_corpus":
        return tools.search_corpus(args.get("query", ""), k=int(args.get("k", 5)),
                                   method=args.get("method", "hybrid"))
    if tool == "get_doc_summary":
        return tools.get_doc_summary(args.get("doc_id", ""))
    if tool == "get_doc":
        return tools.get_doc(args.get("doc_id", ""))
    if tool == "propose_action":
        return tools.propose_action(args.get("kind", ""), target=args.get("target", ""),
                                    params=args.get("params"))
    if tool == "apply_action_dry_run":
        return tools.apply_action_dry_run(args.get("action_id", ""))
    if tool == "mark_done":
        return tools.mark_done(args.get("result", {}))
    return {"ok": False, "message": f"unknown tool {tool!r}"}


def _observation(tool: str, envelope: dict) -> str:
    """Compress a tool result into the short observation the LLM sees next turn.

    WHY compress: progressive disclosure must hold in the PROMPT too — we feed back
    cheap summaries from search/get_doc_summary, but for get_doc we return only a
    confirmation + length, never re-injecting the whole body into context. That is
    the same token discipline the tool tiers enforce, applied to the loop's memory.
    """
    if not envelope.get("ok"):
        return f"REFUSED: {envelope.get('message', 'tool returned ok=false')}"
    if tool == "search_corpus":
        rows = envelope.get("results", [])
        return "hits: " + "; ".join(
            f"{r['id']} (score {r['score']}) — {r['summary'][:60]}" for r in rows
        )
    if tool == "get_doc_summary":
        return (f"summary of {envelope['id']}: {envelope['summary']} "
                f"[full body ~{envelope.get('body_tokens_estimate', '?')} tokens if opened]")
    if tool == "get_doc":
        # Do NOT echo the body back into the running context — just confirm the read.
        return f"read full body of {envelope['id']} ({len(envelope.get('body', ''))} chars). Extract the fix; do not re-open it."
    if tool == "propose_action":
        return f"proposed {envelope.get('kind')} -> action_id={envelope.get('action_id')}. Now dry-run it."
    if tool == "apply_action_dry_run":
        return f"dry-run OK: {envelope.get('plan')}"
    if tool == "mark_done":
        return "done."
    return str(envelope)[:120]


def _decide_prompt(history: list[str], step: int, max_steps: int) -> str:
    """Build the next-decision prompt: incident + procedure + the loop so far.

    The transcript of prior (tool -> observation) pairs is the agent's working
    memory; handing it back each turn is what lets a stateless `ask_json` behave
    as a multi-step agent without a persistent session.
    """
    transcript = "\n".join(history) if history else "(no tools called yet)"
    return (
        "You are an autonomous SRE incident agent choosing ONE next tool call.\n\n"
        f"INCIDENT: {INCIDENT_QUESTION}\n\n"
        f"{OPERATING_PROCEDURE}\n\n"
        f"Tools: search_corpus(query,k,method), get_doc_summary(doc_id), get_doc(doc_id), "
        "propose_action(kind,target,params), apply_action_dry_run(action_id), mark_done(result).\n\n"
        f"Loop so far (step {step}/{max_steps}):\n{transcript}\n\n"
        "Decide the single best NEXT tool call. Respect the operating procedure: "
        "triage on summaries before opening full bodies, and call mark_done once you "
        "can state {root_cause, remediation}. Reply as JSON {reasoning, tool, args}."
    )


def run_agent(*, max_steps: int = 10, max_calls: int = 12) -> AgentRun:
    """Run the observed in-process agent loop and return the AgentRun.

    The loop: ask the LLM for a typed next-tool decision -> dispatch it against
    CorpusTools -> feed back a compressed observation -> repeat until the agent
    calls mark_done or a guardrail stops it.

    Args:
        max_steps: our loop's own iteration cap (belt to the tool-layer budget's
            braces). The loop provably halts even if the model never says done.
        max_calls: the CorpusTools step cap (the tool-layer budget guardrail).

    Returns: an AgentRun(path="observed-orchestration").

    Trade-off demonstrated vs the primary path: we trade copilot's autonomous
    tool-calling for full determinism and zero MCP plumbing — the same tension
    folder 06 (pipeline vs agent) measures head to head.
    """
    tools = CorpusTools(max_calls=max_calls)
    calls: list[ToolCall] = []
    history: list[str] = []

    for step in range(1, max_steps + 1):
        decision = ask_json(_decide_prompt(history, step, max_steps), _DECISION_SCHEMA,
                            transport="oneshot")  # stateless = reproducible decisions
        tool = decision["tool"]
        args = decision.get("args", {}) or {}
        reasoning = decision.get("reasoning", "")

        try:
            envelope = _dispatch(tools, tool, args)
        except BudgetError as e:
            # The tool-layer budget guardrail fired: record it as a refused terminal
            # step so the trace and analysis can show the cap halted the loop.
            calls.append(ToolCall(seq=len(calls) + 1, tool=tool, args=args, ok=False,
                                  result={"ok": False, "message": str(e), "budget": True},
                                  reasoning=reasoning))
            break

        calls.append(ToolCall(seq=len(calls) + 1, tool=tool, args=args,
                              ok=bool(envelope.get("ok")), result=envelope, reasoning=reasoning))
        history.append(f"step {step}: {tool}({args}) -> {_observation(tool, envelope)}")

        if tools.is_done():
            break  # explicit terminal predicate reached — the loop stops here

    final = _final_answer(tools)
    return AgentRun(calls=calls, final_answer=final, path="observed-orchestration",
                    meta={"steps": len(calls)})


def _final_answer(tools: CorpusTools) -> str:
    """Render the agent's mark_done result as a short human-readable answer."""
    res = tools.done_result
    if isinstance(res, dict):
        rc = res.get("root_cause", "")
        rem = res.get("remediation", "")
        return f"Root cause: {rc}\nRemediation: {rem}".strip()
    return str(res) if res is not None else "(agent did not reach mark_done)"


if __name__ == "__main__":
    # Self-test: run the fallback loop and print the observed tool sequence.
    # Run: uv run python 02_auto_rag_agent/observed_agent.py
    run = run_agent()
    print(f"[observed_agent] path={run.path}  calls={len(run.calls)}")
    for c in run.calls:
        print(f"  {c.seq}. {c.tool}({c.args}) ok={c.ok}")
    print("[observed_agent] final:\n", run.final_answer)
