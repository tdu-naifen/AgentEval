"""copilot_mcp_agent.py — PRIMARY path: drive the REAL copilot<->MCP search loop.

Purpose: point the copilot CLI at this folder's MCP server (search_mcp_server.py,
exposing expand/inspect/mark_done/search_state), hand it the symptom + goal +
budget, let copilot run its OWN loop over those tools, and OBSERVE every call by
parsing the `--output-format json` JSONL stream. We do NOT hand-roll the loop —
copilot decides what to expand/inspect and when to mark_done; our code watches and
traces (spec §3.2: copilot-side loop, observed).

Interview concept: *LLM-as-Actor over a bounded search, copilot-side.* The model
gets a typed tool menu + a goal and chooses the calls; the guardrails (budget,
terminal predicate, inspect-before-done) live BELOW this in the tool layer
(search_session.py) and are reinforced here with copilot flags
(--max-autopilot-continues, --deny-tool). The scenario is injected into the MCP
server via env vars in a per-run MCP config.

Where it sits in the loop: Reason+Act (copilot) + Surface (we observe + trace).

Maps to spec §4 (the copilot-side expand/inspect/mark_done loop) and §3.2. Reuses
the build-day copilot-flag findings proven in folder 02's copilot_mcp_agent.py:
  - In `-p` mode copilot does NOT auto-load a workspace `.mcp.json`; force it with
    `--additional-mcp-config @<path>`.
  - `--available-tools=<server>` HIDES the MCP tools; instead deny dangerous
    builtins (--deny-tool shell/write) so our tools stay live and the agent must
    reason through them.
  - Tool calls surface as `tool.execution_start` (toolName/mcpToolName + args) and
    `tool.execution_complete` (success + result.content = our envelope).
"""

from __future__ import annotations

import json
import subprocess

# Bootstrap the `shared` alias for direct import/testing (API.md §1).
import importlib
import pathlib
import sys

_HERE = pathlib.Path(__file__).resolve()
_ROOT = _HERE.parents[1]
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_HERE.parent))
importlib.import_module("00_shared")

from shared._copilot_env import copilot_env  # noqa: E402

from agent import AgentResult, StepRecord, StopReason  # noqa: E402
from search_session import Budget  # noqa: E402
from search_space import Goal, SearchGraph  # noqa: E402

# This folder's MCP server name (copilot prefixes it onto tool names in events).
_MCP_SERVER = "agenteval-search"
_OUR_TOOLS = {"expand", "inspect", "mark_done", "search_state"}


class CopilotMCPUnavailable(RuntimeError):
    """Raised when the real copilot<->MCP path cannot run (so run.py falls back).

    Distinct type WHY: run.py catches exactly this to switch to the observed-loop
    fallback (agent.run_search), the same fall-back-not-crash philosophy as the
    LLM facade. Any other exception is a real bug and should surface.
    """


def _mcp_config(start: str, goal: Goal, budget: Budget) -> dict:
    """Build the per-run MCP config that launches our server with the scenario.

    The scenario (symptom/goal/budget) is passed to the stdio server via env vars
    it reads in `_session_from_env()`. Writing a fresh config per run lets one
    server module serve either scenario without code changes.
    """
    return {
        "mcpServers": {
            _MCP_SERVER: {
                "command": "uv",
                "args": ["run", "python",
                         "04_autonomous_search_agent/search_mcp_server.py", "--serve"],
                "env": {
                    "SEARCH_START": start,
                    "SEARCH_DOMAIN": goal.domain,
                    "SEARCH_MAX_STEPS": str(budget.max_steps),
                    "SEARCH_MAX_TOKENS": str(budget.max_tokens),
                },
            }
        }
    }


def _build_prompt(start: str, goal: Goal, budget: Budget) -> str:
    """Assemble the single autopilot prompt: role + goal + budget + tool protocol.

    One prompt (not hand-driven turns) because the whole point is that COPILOT
    runs the loop. We state the symptom, the exact terminal predicate, the budget,
    and the tool protocol, then let it choose and sequence the calls itself.
    """
    return (
        "You are an autonomous incident-search agent. Your ONLY tools come from the "
        f"'{_MCP_SERVER}' MCP server: search_state, expand, inspect, mark_done. Do "
        "not use shell, git, or web tools.\n\n"
        f"SYMPTOM (start node): {start}\n"
        f"GOAL — a node is the goal IFF ALL hold: {goal.describe()}\n"
        f"BUDGET: max {budget.max_steps} steps, max {budget.max_tokens} body-tokens "
        "(inspect spends tokens; the loop halts when either runs out).\n\n"
        "PROTOCOL:\n"
        "1. Call search_state to see your frontier and budget.\n"
        "2. expand a discovered node to reveal its neighbors (cheap). Start from the symptom.\n"
        "3. inspect a promising node to read it and test the goal constraints (costs tokens).\n"
        "4. When an INSPECTED node satisfies every constraint, call mark_done on it.\n"
        "Reach the goal with the FEWEST inspects. If you cannot reach it within budget, "
        "stop — do not loop on no-ops. Begin."
    )


def _parse_envelope(content) -> dict:
    """Pull our {ok,message,...} tool envelope out of a tool.execution_complete result.

    copilot reports an MCP tool's return as `result.content` (a JSON string, or
    already a dict). Normalize to a dict; a parse failure yields {} so one odd
    event never breaks the trace.
    """
    if isinstance(content, dict):
        return content
    if isinstance(content, str):
        try:
            return json.loads(content)
        except json.JSONDecodeError:
            return {}
    return {}


def _strip_server(tool_name: str) -> str:
    """Map 'agenteval-search-expand' -> 'expand' (best-effort)."""
    prefix = f"{_MCP_SERVER}-"
    return tool_name[len(prefix):] if tool_name.startswith(prefix) else tool_name


def _events_to_steps(events: list[dict]) -> list[StepRecord]:
    """Reduce the JSONL event list to our StepRecord trace.

    WHY pair start/complete: `tool.execution_start` carries the chosen tool + args
    (the decision), `tool.execution_complete` carries the result envelope (the
    outcome). Matching them by toolCallId reconstructs each step the agent ran —
    the observation that makes the copilot-side loop auditable (spec §3.2).
    """
    starts: dict[str, dict] = {}
    steps: list[StepRecord] = []
    last_reasoning = ""
    seq = 0
    for ev in events:
        etype = ev.get("type", "")
        data = ev.get("data", {}) or {}
        if etype == "assistant.reasoning" and data.get("content"):
            last_reasoning = data["content"]
        elif etype == "tool.execution_start":
            tcid = data.get("toolCallId")
            if tcid:
                starts[tcid] = data
        elif etype == "tool.execution_complete":
            start = starts.get(data.get("toolCallId"), {})
            bare = start.get("mcpToolName") or _strip_server(start.get("toolName", ""))
            if bare not in _OUR_TOOLS:
                continue  # ignore any non-search tool copilot might touch
            seq += 1
            env = _parse_envelope((data.get("result") or {}).get("content"))
            args = start.get("arguments", {}) or {}
            steps.append(StepRecord(
                n=seq,
                action=bare,
                target=str(args.get("node", "")),
                reason=last_reasoning[:160],
                result=env.get("message", json.dumps(env)[:120]),
                budget=env.get("budget", ""),
            ))
            last_reasoning = ""
    return steps


def run_agent(
    start: str,
    goal: Goal,
    *,
    budget: Budget,
    graph: SearchGraph | None = None,
    max_continues: int | None = None,
    timeout: float = 240.0,
) -> AgentResult:
    """Drive the real copilot<->MCP search loop once; return the observed AgentResult.

    Args:
        start, goal, budget: the scenario (injected into the MCP server via env).
        graph: a prebuilt SearchGraph for the post-hoc verdict computation.
        max_continues: copilot-side step cap (--max-autopilot-continues), a second
            line of defense ON TOP of the tool-layer budget (spec §3.2). Defaults
            to a little above the tool-layer step cap so copilot gets a couple of
            "budget exhausted" refusals (the guardrail visibly firing) then stops.
        timeout: hard wall-clock cap; copilot is a network call, never hang a demo.

    Returns: an AgentResult(path="copilot-mcp") whose stop_reason is derived from
        what the tools recorded (goal latched vs not). We recompute best-so-far by
        re-deriving it from the observed inspect results.
    Raises: CopilotMCPUnavailable if the subprocess fails or no tool calls were
        observed — run.py treats that as "fall back to the observed loop".

    The flags encode the build-day findings (see module docstring): force-load our
    MCP config, disable the builtin GitHub MCP, deny dangerous builtins so the
    agent must reason through OUR tools, and bound the loop.
    """
    graph = graph or SearchGraph()
    # Cap copilot's autopilot a little above the tool-layer step budget: the tools
    # refuse every action past the step cap, so a couple extra continues just show
    # the guardrail firing before copilot gives up.
    if max_continues is None:
        max_continues = budget.max_steps + 3
    # Write the per-run MCP config INSIDE this folder (gitignored) so copilot can
    # --additional-mcp-config it. A fixed dotfile name (not a random temp in the
    # repo root) keeps any stray file contained and out of version control. Runs
    # are sequential, so reusing the name is safe; we delete it in `finally`.
    cfg = _mcp_config(start, goal, budget)
    cfg_path = _HERE.parent / ".search_mcp_config.json"
    cfg_rel = f"04_autonomous_search_agent/{cfg_path.name}"  # relative to repo-root cwd
    cfg_path.write_text(json.dumps(cfg))
    try:
        cmd = [
            "copilot", "-p", _build_prompt(start, goal, budget),
            "--output-format", "json", "--silent",
            "--allow-all-tools",  # headless: no interactive permission prompts
            "--additional-mcp-config", f"@{cfg_rel}",  # force-load OUR server (see findings)
            "--disable-builtin-mcps",  # drop github-mcp-server noise; we only want search
            "--deny-tool", "shell",  # copilot-side guardrail: no escape hatch
            "--deny-tool", "write",
            "--max-autopilot-continues", str(max_continues),  # bound the loop
        ]
        try:
            proc = subprocess.run(
                cmd, capture_output=True, text=True, timeout=timeout,
                env=copilot_env(),       # inject GitHub OAuth token (no API keys)
                cwd=str(_ROOT),          # repo root: configs + server path resolve here
            )
        except (subprocess.TimeoutExpired, OSError, FileNotFoundError) as e:
            raise CopilotMCPUnavailable(f"copilot subprocess failed: {e}") from e
        if proc.returncode != 0:
            first = (proc.stderr or "").strip().splitlines()
            raise CopilotMCPUnavailable(
                f"copilot exited {proc.returncode}: {first[0] if first else '?'}")

        events: list[dict] = []
        for line in proc.stdout.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    finally:
        # Clean up the per-run MCP config; tracing/observation already captured.
        try:
            cfg_path.unlink()
        except OSError:
            pass

    steps = _events_to_steps(events)
    if not steps:
        # MCP didn't actually drive (server didn't load, model refused, etc.).
        raise CopilotMCPUnavailable("no search MCP tool calls observed in copilot output")

    # Derive the outcome from what the tools recorded. A successful run ends on an
    # accepted mark_done; otherwise we treat it as a budget/clean stop and rebuild
    # best-so-far from the observed inspect verdicts.
    goal_node, best_id, best_score = _derive_outcome(steps, start, goal, graph)
    stop = StopReason.GOAL_REACHED if goal_node else StopReason.BUDGET_EXHAUSTED
    return AgentResult(
        stop_reason=stop, goal_node=goal_node, best_id=best_id, best_score=best_score,
        steps=steps, session=None, path="copilot-mcp",
    )


def _derive_outcome(steps: list[StepRecord], start: str, goal: Goal,
                    graph: SearchGraph) -> tuple[str | None, str | None, int]:
    """Recompute goal/best-so-far from the observed steps (the harness's verdict).

    WHY recompute rather than trust the stream text: the terminal predicate is the
    harness's to decide. We replay the observed inspects through `is_terminal` on
    the real docs, so success and best-so-far are grounded in the predicate, not in
    copilot's narration. A node counts as the goal only if an ACCEPTED mark_done
    targeted it.
    """
    from search_space import is_terminal
    best_id, best_score = None, -1
    inspected: set[str] = set()
    for st in steps:
        if st.action == "inspect" and st.target:
            doc = graph.node(st.target)
            if doc is not None:
                inspected.add(st.target)
                score = is_terminal(doc, goal).score
                if score > best_score:
                    best_score, best_id = score, st.target
    goal_node = None
    for st in steps:
        if st.action == "mark_done" and st.target in inspected:
            doc = graph.node(st.target)
            if doc is not None and is_terminal(doc, goal).terminal and "ACCEPTED" in st.result:
                goal_node = st.target
    return goal_node, best_id, best_score


if __name__ == "__main__":
    # Self-test: drive the real copilot loop on the CPU scenario and print the
    # observed tool sequence. Run:
    #   uv run python 04_autonomous_search_agent/copilot_mcp_agent.py
    res = run_agent("alert_high_cpu", Goal(domain="cpu"), budget=Budget(max_steps=7))
    print(f"[copilot_mcp_agent] path={res.path} stop={res.stop_reason.value} "
          f"goal={res.goal_node} steps={len(res.steps)}")
    for s in res.steps:
        print(f"  {s.n}. {s.action} {s.target} -> {s.result[:70]}")
