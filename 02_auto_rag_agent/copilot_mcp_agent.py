"""copilot_mcp_agent.py — PRIMARY path: drive the REAL copilot<->MCP agent loop.

Purpose: point the copilot CLI at the project's `.mcp.json` (our Python MCP tool
server), hand it the incident + operating procedure, let copilot run its OWN
ReAct loop over the tools, and OBSERVE every tool call by parsing the
`--output-format json` JSONL stream. We do NOT hand-roll the loop — copilot
decides what to retrieve and act on; our code only watches and traces.

Interview concept: *LLM-as-Actor with a copilot-side agent loop (spec §3.2).*
The model is given a typed tool menu and a goal; it chooses the calls. Our job is
Context-Gathering observability: turn the stream into an auditable sequence of
ToolCalls so we can prove progressive disclosure and that the guardrails held.

Where it sits in the loop: Reason+Act (copilot) + Surface (we observe). The
guardrails live BELOW this in the tool layer (tools.py) and are reinforced here
with copilot flags (--max-autopilot-continues, --deny-tool).

Maps to spec §3.2 (copilot-side loop, observed via JSONL) and the API.md §5
"pointing copilot at the server" walkthrough.

Build-day findings (verified 2026-06-26, copilot 1.0.65), why the flags are what
they are:
  - In `-p` one-shot mode copilot does NOT auto-load the workspace `.mcp.json`;
    it must be forced with `--additional-mcp-config @.mcp.json`. (Auto-load only
    happens in interactive mode.)
  - `--available-tools='agenteval-corpus'` does NOT expose the MCP tools (it
    hides them and leaves only builtins) — so we gate by DENYING dangerous
    builtins (--deny-tool shell/write) instead, which keeps the MCP tools live.
  - Tool calls surface as `tool.execution_start` (toolName/mcpToolName + args) and
    `tool.execution_complete` (success + result.content = our JSON envelope).
"""

from __future__ import annotations

import json
import subprocess

# Bootstrap the `shared` alias for direct import/testing (API.md §1).
import importlib
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
importlib.import_module("00_shared")

from shared._copilot_env import copilot_env  # noqa: E402

from agent_trace import (  # noqa: E402
    INCIDENT_QUESTION,
    OPERATING_PROCEDURE,
    AgentRun,
    ToolCall,
)

# Our MCP tool names, prefixed by copilot with the server name in its event
# stream (e.g. "agenteval-corpus-search_corpus"). We map back to the bare name.
_MCP_SERVER = "agenteval-corpus"
_OUR_TOOLS = {
    "search_corpus", "get_doc_summary", "get_doc",
    "propose_action", "apply_action_dry_run", "mark_done",
}


class CopilotMCPUnavailable(RuntimeError):
    """Raised when the real copilot<->MCP path cannot run (so run.py falls back).

    Distinct type WHY: run.py catches exactly this to switch to the observed-
    orchestration fallback, the same fall-back-not-crash philosophy as the LLM
    facade (llm.py). Any other exception is a real bug and should surface.
    """


def _build_prompt() -> str:
    """Assemble the single autopilot prompt: role + incident + operating procedure.

    One prompt (not a hand-driven multi-turn) because the whole point is that
    COPILOT runs the loop: we state the goal and the cost discipline, then let it
    choose and sequence the tool calls itself.
    """
    return (
        "You are an autonomous SRE incident agent. Your ONLY tools come from the "
        f"'{_MCP_SERVER}' MCP server: search_corpus, get_doc_summary, get_doc, "
        "propose_action, apply_action_dry_run, mark_done. Use those tools — do not "
        "use shell, git, or web tools.\n\n"
        f"INCIDENT: {INCIDENT_QUESTION}\n\n"
        f"{OPERATING_PROCEDURE}"
    )


def _parse_envelope(content) -> dict:
    """Pull our {ok,message,...} tool envelope out of a tool.execution_complete result.

    copilot reports an MCP tool's return as `result.content`, which is the JSON
    string our server emitted (sometimes already a dict). We normalize to a dict so
    the analyzer reads results uniformly. Best-effort: a parse failure yields {} so
    one odd event never breaks the trace.
    """
    if isinstance(content, dict):
        return content
    if isinstance(content, str):
        try:
            return json.loads(content)
        except json.JSONDecodeError:
            return {}
    return {}


def _events_to_calls(events: list[dict]) -> tuple[list[ToolCall], str]:
    """Reduce the JSONL event list to our ToolCall trace + the final answer text.

    WHY pair start/complete: `tool.execution_start` carries the chosen tool + args
    (the decision), `tool.execution_complete` carries success + the result envelope
    (the outcome). Matching them by toolCallId reconstructs each step exactly as the
    agent ran it — the observation that makes the loop auditable (spec §3.2).
    """
    starts: dict[str, dict] = {}  # toolCallId -> start event data
    calls: list[ToolCall] = []
    final_chunks: list[str] = []
    last_reasoning = ""
    seq = 0

    for ev in events:
        etype = ev.get("type", "")
        data = ev.get("data", {}) or {}

        # Track the most recent reasoning so we can attach the agent's "why" to the
        # next tool call it makes (copilot reasons, then calls).
        if etype == "assistant.reasoning" and data.get("content"):
            last_reasoning = data["content"]

        elif etype == "tool.execution_start":
            tcid = data.get("toolCallId")
            if tcid:
                starts[tcid] = data

        elif etype == "tool.execution_complete":
            tcid = data.get("toolCallId")
            start = starts.get(tcid, {})
            bare = start.get("mcpToolName") or _strip_server(start.get("toolName", ""))
            if bare not in _OUR_TOOLS:
                continue  # ignore any non-corpus tool copilot might touch
            seq += 1
            result = _parse_envelope((data.get("result") or {}).get("content"))
            calls.append(
                ToolCall(
                    seq=seq,
                    tool=bare,
                    args=start.get("arguments", {}) or {},
                    # Trust our envelope's ok flag over copilot's transport-level
                    # success: a whitelist refusal is a *successful* tool call that
                    # returns ok=False, and that distinction is the guardrail lesson.
                    ok=bool(result.get("ok", data.get("success", False))),
                    result=result,
                    reasoning=last_reasoning[:200],
                )
            )
            last_reasoning = ""

        elif etype == "assistant.message" and data.get("content"):
            final_chunks.append(data["content"])

    final = final_chunks[-1] if final_chunks else ""
    return calls, final


def _strip_server(tool_name: str) -> str:
    """Map 'agenteval-corpus-search_corpus' -> 'search_corpus' (best-effort)."""
    prefix = f"{_MCP_SERVER}-"
    return tool_name[len(prefix):] if tool_name.startswith(prefix) else tool_name


def run_agent(*, max_continues: int = 12, timeout: float = 240.0) -> AgentRun:
    """Drive the real copilot<->MCP loop once and return the observed AgentRun.

    Args:
        max_continues: copilot-side step cap (--max-autopilot-continues). A second
            line of defense ON TOP of the tool layer's CorpusTools(max_calls=...);
            autonomy is only safe with a bounded loop (spec §3.2 guardrails).
        timeout: hard wall-clock cap; copilot is a network call, so a demo must
            never hang (cost/latency guardrail, spec §7).

    Returns: an AgentRun(path="copilot-mcp") with the observed tool calls + answer.
    Raises: CopilotMCPUnavailable if the subprocess fails or no tool calls were
        observed — run.py treats that as "fall back to observed orchestration".

    The flags encode the build-day findings (see module docstring): force-load our
    MCP config, disable the builtin GitHub MCP, deny dangerous builtins so the
    agent must reason through OUR tools, and bound the loop.
    """
    cmd = [
        "copilot", "-p", _build_prompt(),
        "--output-format", "json", "--silent",
        "--allow-all-tools",  # headless: no interactive permission prompts
        "--additional-mcp-config", "@.mcp.json",  # force-load OUR server (see findings)
        "--disable-builtin-mcps",  # drop github-mcp-server noise; we only want corpus
        "--deny-tool", "shell",  # copilot-side guardrail: no shell/write escape hatch
        "--deny-tool", "write",
        "--max-autopilot-continues", str(max_continues),  # bound the loop
    ]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            env=copilot_env(),  # inject the GitHub OAuth token (no API keys)
            cwd=str(pathlib.Path(__file__).resolve().parents[1]),  # repo root: .mcp.json lives here
        )
    except (subprocess.TimeoutExpired, OSError, FileNotFoundError) as e:
        raise CopilotMCPUnavailable(f"copilot subprocess failed: {e}") from e

    if proc.returncode != 0:
        first = (proc.stderr or "").strip().splitlines()
        raise CopilotMCPUnavailable(f"copilot exited {proc.returncode}: {first[0] if first else '?'}")

    # Parse JSONL: one event per line; skip non-JSON lines so a stray log line
    # never breaks observation (same robustness as copilot_oneshot.py).
    events: list[dict] = []
    for line in proc.stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            continue

    calls, final = _events_to_calls(events)
    if not calls:
        # MCP didn't actually drive (server didn't load, model refused, etc.).
        raise CopilotMCPUnavailable("no MCP tool calls observed in copilot output")

    usage = next((e.get("usage", {}) for e in events if e.get("type") == "result"), {})
    return AgentRun(
        calls=calls,
        final_answer=final,
        path="copilot-mcp",
        meta={"usage": usage, "n_events": len(events)},
    )


if __name__ == "__main__":
    # Self-test: drive the real loop and print the observed tool sequence.
    # Run: uv run python 02_auto_rag_agent/copilot_mcp_agent.py
    run = run_agent()
    print(f"[copilot_mcp_agent] path={run.path}  calls={len(run.calls)}")
    for c in run.calls:
        print(f"  {c.seq}. {c.tool}({c.args}) ok={c.ok}")
    print("[copilot_mcp_agent] final:", run.final_answer[:200])
