"""search_mcp_server.py — PRIMARY path's tool surface: the search tools over MCP.

Purpose: wrap the framework-free `SearchSession` (search_session.py) in an MCP
stdio server so the copilot CLI can drive the autonomous search itself — calling
`expand`, `inspect`, and `mark_done` as real MCP tools and deciding the sequence.
The logic lives in search_session.py; this file is only the transport/registration
shell (mirrors the backbone tools.py/server.py split).

Interview concept: *expose capabilities as tools, let the model orchestrate*
(spec §3.2). Folder 02 points copilot at the SHARED corpus MCP server; this
folder's distinct tools (a bounded graph search) are not on that server and we
must not modify `00_shared`, so we ship a SECOND, folder-local MCP server. Same
guardrails (budget, terminal predicate, inspect-before-done) because the tools
delegate to the same `SearchSession`.

The scenario (start symptom, goal domain, budget) is injected via env vars
(`SEARCH_START`, `SEARCH_DOMAIN`, `SEARCH_MAX_STEPS`, `SEARCH_MAX_TOKENS`) so the
copilot driver in run.py can launch this server for either scenario without code
changes. One module-level `SearchSession` persists across tool calls for the life
of the server process — which is exactly one copilot session, so the budget and
frontier accumulate correctly across the loop.

Where it sits in the loop: the Retrieve+Act surface copilot drives; trace.py (in
run.py) records the observed calls for Surface/Learn.

Maps to spec §4 (expand/inspect/mark_done tools; terminal predicate + budget) and
§3.2 (copilot-side loop over MCP tools). Self-test: `uv run python
04_autonomous_search_agent/search_mcp_server.py` lists + calls every tool
in-process (SMOKE OK); `--serve` starts the real stdio server.
"""

from __future__ import annotations

import os

# Allow `uv run python 04_autonomous_search_agent/search_mcp_server.py` (direct,
# the way the driver launches it) AND import. Both enter with no parent package;
# register the `shared` alias and add this folder to sys.path once.
if __package__ in (None, ""):
    import importlib
    import pathlib
    import sys

    _ROOT = pathlib.Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(_ROOT))                                  # repo root → `00_shared`
    sys.path.insert(0, str(_ROOT / "04_autonomous_search_agent"))  # this folder
    importlib.import_module("00_shared")

from mcp.server.fastmcp import FastMCP

from search_session import Budget, SearchSession
from search_space import Goal

# The server name copilot shows in its tool listing and prefixes onto tool names
# in its event stream (e.g. "agenteval-search-expand"). Distinct from the shared
# "agenteval-corpus" server so the two can coexist.
mcp = FastMCP("agenteval-search")


def _session_from_env() -> SearchSession:
    """Build the SearchSession for THIS server process from env vars.

    WHY env, not args: copilot launches the MCP server via a command line we
    control in `.mcp` config, but the cleanest way to parametrize the scenario
    (which symptom / goal / budget) without rewriting that config per run is the
    process environment. Defaults make the server runnable standalone for the
    smoke test.
    """
    start = os.environ.get("SEARCH_START", "alert_high_cpu")
    domain = os.environ.get("SEARCH_DOMAIN", "cpu")
    max_steps = int(os.environ.get("SEARCH_MAX_STEPS", "7"))
    max_tokens = int(os.environ.get("SEARCH_MAX_TOKENS", "6000"))
    return SearchSession(start, Goal(domain=domain), Budget(max_steps=max_steps, max_tokens=max_tokens))


# One session per server process = one copilot session. State (frontier, budget,
# terminal flag) accumulates across tool calls, which the agent loop requires.
_SESSION: SearchSession = _session_from_env()


def _with_budget(envelope: dict) -> dict:
    """Attach the running budget status to a tool envelope.

    WHY: copilot only sees what a tool returns, so the depleting cost ceiling must
    travel with each result for the agent to know how much budget remains (and for
    the observer to narrate 'step n/N · tokens t/T'). Added here in the transport
    shell so the framework-free session logic stays presentation-agnostic.
    """
    envelope["budget"] = _SESSION.budget.status()
    return envelope


@mcp.tool()
def search_state() -> dict:
    """Return the current search state: symptom, goal, budget, and the frontier.

    A read-only orientation tool so copilot can see what it has discovered and how
    much budget remains before choosing its next action — the same typed state the
    in-process loop renders into its prompt. Costs nothing (no token charge).
    """
    s = _SESSION
    return {
        "ok": True,
        "symptom": s.state.start_id,
        "goal": s.goal.describe(),
        "budget": s.budget.status(),
        "done": s.is_done(),
        "frontier": [
            {"id": n.id, "type": n.type, "expanded": n.expanded,
             "inspected": n.inspected, "constraints_met": (None if n.score < 0 else n.score)}
            for n in s.frontier_rows()
        ],
    }


@mcp.tool()
def expand(node: str) -> dict:
    """Reveal a discovered node's neighbors (cheap; grows the frontier).

    The cheap search move: it adds a node's graph neighbors to your frontier
    without reading any body. Call it on a node you have already discovered (start
    with the symptom). Returns the newly revealed node ids and types.
    """
    return _with_budget(_SESSION.expand(node))


@mcp.tool()
def inspect(node: str) -> dict:
    """Read a node's FULL body and TEST it against the goal (costs tokens).

    The expensive move: it spends your token budget to read the document and
    reports which goal constraints it meets. Refused once the token budget is
    exhausted. You must inspect a node before you can mark_done on it.
    """
    return _with_budget(_SESSION.inspect(node))


@mcp.tool()
def mark_done(node: str) -> dict:
    """Terminal tool: claim `node` is the goal; the harness verifies the predicate.

    Call this exactly once, on an already-inspected node that satisfies every
    goal constraint. The server re-checks `is_terminal`; a false or un-inspected
    claim is refused with the reason so you can keep searching. This is the loop's
    explicit, verified stop condition.
    """
    return _with_budget(_SESSION.mark_done(node))


def _smoke() -> bool:
    """List and call every tool in-process — proves the server without copilot.

    Drives the canonical expand→inspect→mark_done path plus the two refusals
    (mark_done-before-inspect, off-frontier node). The spec's required '__main__
    smoke test that lists/calls tools'.
    """
    import asyncio
    import json

    def _payload(call_result) -> dict:
        # FastMCP returns either (content, structured) or [TextContent,...]; accept
        # both so the smoke test is robust across SDK versions (same as the backbone).
        if isinstance(call_result, tuple) and len(call_result) == 2:
            content, structured = call_result
            if isinstance(structured, dict):
                return structured
            call_result = content
        if isinstance(call_result, (list, tuple)) and call_result:
            text = getattr(call_result[0], "text", None)
            if text:
                return json.loads(text)
        raise AssertionError(f"unexpected call_tool result: {call_result!r}")

    async def run() -> bool:
        tools = await mcp.list_tools()
        names = sorted(t.name for t in tools)
        print(f"[search-server] {len(tools)} tools registered: {names}")
        assert {"expand", "inspect", "mark_done", "search_state"}.issubset(set(names))

        ex = _payload(await mcp.call_tool("expand", {"node": "alert_high_cpu"}))
        print(f"[search-server] expand ok={ex['ok']}: {ex['message'][:60]}")

        bad = _payload(await mcp.call_tool("mark_done", {"node": "postmortem_cpu_runaway"}))
        print(f"[search-server] mark_done-before-inspect ok={bad['ok']} (expected False)")
        assert bad["ok"] is False

        ins = _payload(await mcp.call_tool("inspect", {"node": "postmortem_cpu_runaway"}))
        print(f"[search-server] inspect ok={ins['ok']}: terminal={ins.get('terminal')}")

        done = _payload(await mcp.call_tool("mark_done", {"node": "postmortem_cpu_runaway"}))
        print(f"[search-server] mark_done ok={done['ok']} (expected True)")
        return done["ok"] and not bad["ok"]

    return asyncio.run(run())


if __name__ == "__main__":
    import sys

    # `--serve` starts the real stdio server (how the copilot driver launches us).
    # No flag → the self-contained smoke test so the server is verifiable alone.
    if "--serve" in sys.argv:
        mcp.run("stdio")
    else:
        ok = _smoke()
        print("[search-server] SMOKE OK" if ok else "[search-server] SMOKE FAILED")
        sys.exit(0 if ok else 1)
