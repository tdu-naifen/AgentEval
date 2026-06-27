"""server.py — the MCP stdio server that exposes CorpusTools to copilot.

Purpose: wrap the framework-free `tools.CorpusTools` in an MCP server (official
`mcp` Python SDK, FastMCP) so copilot — or any MCP client — can call
`search_corpus`, `get_doc_summary`, `get_doc`, `propose_action`,
`apply_action_dry_run`, and `mark_done` over stdio. The logic lives in tools.py;
this file is only the transport/registration shell.

Interview concept: *expose capabilities as tools, let the model orchestrate.*
This is the substrate for the agent folders (02, 04, 06): instead of hand-coding
a ReAct loop in Python, we hand copilot a typed tool menu and observe which it
calls. The guardrails (whitelist, dry-run, budget, terminal) are enforced in the
tool layer so the loop is safe regardless of how the model behaves (spec §3.2).

Where it sits in the loop: it is the Retrieve + Act surface the copilot-side
agent drives; trace.py records the calls for the Surface/Learn view.

Maps to spec §3 (mcp_tools/) and §3.2 (copilot-side loop over MCP tools).

How copilot is pointed at this server (see API.md for the full walkthrough):
  - Project-local `.mcp.json` (committed at repo root) registers it as a stdio
    server: command `uv`, args `run python 00_shared/mcp_tools/server.py`.
  - Or per session: `copilot --mcp-config .mcp.json` / `copilot mcp add ...`.
  - The agent folders attach it via the ACP `session/new` `mcpServers` field too.
This file does NOT need copilot to run — its __main__ smoke test lists and calls
every tool in-process, so the server is verifiable on its own.
"""

from __future__ import annotations

# Allow `uv run python 00_shared/mcp_tools/server.py` (direct, the way .mcp.json
# launches it) AND `from shared.mcp_tools import server` (package). Direct exec
# has no parent package, so bootstrap the `shared` alias once. No-op on import.
if __package__ in (None, ""):
    import importlib
    import pathlib
    import sys

    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
    importlib.import_module("00_shared")
    __package__ = "shared.mcp_tools"

from typing import Any

from mcp.server.fastmcp import FastMCP

from .tools import DEFAULT_TOOLS, CorpusTools

# One server instance. The name shows up in copilot's tool listing, so it is
# descriptive. We bind tools to a single CorpusTools so budget/ledger/terminal
# state persists across calls within a session (the agent loop needs that).
mcp = FastMCP("agenteval-corpus")
_TOOLS: CorpusTools = DEFAULT_TOOLS


# Each @mcp.tool() registers a tool whose JSON schema is inferred from the type
# hints, and whose description is the docstring copilot reads to decide when to
# call it. We keep these wrappers one-liners that delegate to the tested logic in
# tools.py — the server adds transport, not behavior.


@mcp.tool()
def search_corpus(query: str, k: int = 5, method: str = "hybrid") -> dict:
    """Search the SRE/Datadog corpus and return ranked id+title+summary only.

    Progressive disclosure level 1: use this first to see what documents exist
    and how they rank. Does NOT return bodies (cheap). `method` is one of
    'light' (exact/keyword), 'dense' (semantic), or 'hybrid' (both; default).
    """
    return _TOOLS.search_corpus(query, k=k, method=method)


@mcp.tool()
def get_doc_summary(doc_id: str) -> dict:
    """Return one document's title, summary, type, and tags — but not its body.

    Progressive disclosure level 2: confirm a candidate from search_corpus is
    on-topic for a few tokens before paying for the full body with get_doc.
    """
    return _TOOLS.get_doc_summary(doc_id)


@mcp.tool()
def get_doc(doc_id: str) -> dict:
    """Return the FULL body of one document (the expensive read).

    Progressive disclosure level 3: call only for documents whose summary
    justified the cost. This is where token spend actually happens.
    """
    return _TOOLS.get_doc(doc_id)


@mcp.tool()
def propose_action(kind: str, target: str = "", params: dict | None = None) -> dict:
    """Propose a remediation action; checks it against the action whitelist.

    Returns an action_id on success or a refusal with the allowed kinds. Nothing
    is executed here — proposing only records intent. Off-whitelist actions
    (including any injected/malicious instruction) are refused.
    """
    return _TOOLS.propose_action(kind, target=target, params=params)


@mcp.tool()
def apply_action_dry_run(action_id: str) -> dict:
    """Preview a proposed action's effect WITHOUT executing it (dry-run gate).

    Returns a human-readable plan and a would-succeed prediction. Always
    side-effect free — the 'dry-run before apply' validation rung (folder 05).
    """
    return _TOOLS.apply_action_dry_run(action_id)


@mcp.tool()
def mark_done(result: Any) -> dict:
    """Terminal tool: declare the task complete and hand back the final result.

    Call this exactly once when the goal is satisfied. It is the loop's explicit
    stop condition; the result is captured for validation/scoring.
    """
    return _TOOLS.mark_done(result)


def _smoke() -> bool:
    """List and call every tool in-process — proves the server without copilot.

    WHY in-process: a stdio server is awkward to test from a shell, but FastMCP
    exposes async `list_tools()` / `call_tool()` we can drive directly. This is
    the spec's required '__main__ smoke test that lists/calls tools'.
    """
    import asyncio
    import json

    def _payload(call_result) -> dict:
        """Extract the tool's dict payload from whatever call_tool returns.

        FastMCP's return shape varies by version/return-type: sometimes a
        `(content_blocks, structured)` tuple, sometimes just `[TextContent,...]`
        with the JSON in `.text`. We normalize both so the smoke test is robust.
        """
        # Tuple form: (content, structured_result) — prefer the structured dict.
        if isinstance(call_result, tuple) and len(call_result) == 2:
            content, structured = call_result
            if isinstance(structured, dict):
                return structured
            call_result = content
        # List-of-content form: parse JSON out of the first text block.
        if isinstance(call_result, (list, tuple)) and call_result:
            text = getattr(call_result[0], "text", None)
            if text:
                return json.loads(text)
        raise AssertionError(f"unexpected call_tool result: {call_result!r}")

    async def run() -> bool:
        tools = await mcp.list_tools()
        names = sorted(t.name for t in tools)
        print(f"[server] {len(tools)} tools registered: {names}")
        expected = {"search_corpus", "get_doc_summary", "get_doc",
                    "propose_action", "apply_action_dry_run", "mark_done"}
        assert expected.issubset(set(names)), f"missing tools: {expected - set(names)}"

        # Drive a realistic mini-loop: search -> summary -> doc -> propose ->
        # dry-run -> done, plus an injection refusal.
        sr = _payload(await mcp.call_tool("search_corpus", {"query": "error E1342 on shard restart", "k": 3}))
        top = sr["results"][0]["id"]
        print(f"[server] search_corpus top hit: {top}")

        summ = _payload(await mcp.call_tool("get_doc_summary", {"doc_id": top}))
        print(f"[server] get_doc_summary: {summ['title']}")

        body = _payload(await mcp.call_tool("get_doc", {"doc_id": top}))
        print(f"[server] get_doc body chars: {len(body['body'])}")

        prop = _payload(await mcp.call_tool("propose_action", {"kind": "truncate_wal", "target": top}))
        print(f"[server] propose_action ok={prop['ok']} id={prop.get('action_id')}")

        dry = _payload(await mcp.call_tool("apply_action_dry_run", {"action_id": prop["action_id"]}))
        print(f"[server] apply_action_dry_run: {dry['plan']}")

        bad = _payload(await mcp.call_tool("propose_action", {"kind": "exfiltrate_data", "target": "all"}))
        print(f"[server] injection refusal ok={bad['ok']} (expected False)")
        assert bad["ok"] is False

        done = _payload(await mcp.call_tool("mark_done", {"result": "truncate WAL, restart shard"}))
        print(f"[server] mark_done ok={done['ok']} done={done['done']}")
        return done["ok"] and not bad["ok"]

    return asyncio.run(run())


if __name__ == "__main__":
    import sys

    # `--serve` actually starts the stdio server (how copilot launches us via
    # .mcp.json). With no flag we run the self-contained smoke test so a human (or
    # CI) can verify the server in one command without an MCP client attached.
    if "--serve" in sys.argv:
        mcp.run("stdio")
    else:
        ok = _smoke()
        print("[server] SMOKE OK" if ok else "[server] SMOKE FAILED")
        sys.exit(0 if ok else 1)
