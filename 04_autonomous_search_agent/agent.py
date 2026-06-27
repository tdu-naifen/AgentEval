"""agent.py — the autonomous search loop driver (FALLBACK: observed in-process).

Purpose: drive a search over `SearchSession` where THE MODEL decides the next
action each step (expand / inspect / mark_done) until the state reaches the
terminal predicate OR a budget is exhausted. This is the OBSERVED-LOOP path: our
code asks `shared.llm.ask_json` for the next action and applies it to the tool
layer in-process. It is the guaranteed-to-run fallback; `search_mcp_server.py` +
the copilot driver in `run.py` are the primary copilot-side path. BOTH call the
identical tools in `search_session.py`, so the lesson is the same either way.

Interview concept: *autonomy is only safe with a stop condition.* This is the
contrast to folder 02: there the agent freely retrieves; here it drives a bounded
state-space search with an EXPLICIT terminal predicate and a budget, and gives up
gracefully (best-so-far) when the goal is unreachable. We supply the tools, the
predicate, and the budget — the model supplies the policy — and we OBSERVE every
step into a trace.

WHY an observed loop rather than only copilot-side: the search tools
(`expand`/`inspect`) are folder-specific and not on the shared MCP server (which
we must not modify); the observed loop gives reliable trace capture plus a hard,
harness-enforced token budget. Same tools, same predicate, same budget — just
driven from Python (spec §6: "every folder runs on the fallback alone").

Where it sits in the loop: Reason/Act (the agent picks tools) wrapped by Validate
(the terminal predicate) and Surface (every step is traced).

Maps to spec §3.2 (observe + guardrail the loop), §4 (terminal predicate +
budget; success and budget-exhaustion paths), §7 (cost control / termination).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

# Allow direct execution (`uv run python 04_autonomous_search_agent/agent.py`) for
# the __main__ smoke test AND import from run.py. Put the repo root on sys.path
# (for `00_shared`/`shared`) and this folder (for the sibling modules), then
# register the `shared` alias once; idempotent if run.py already did it.
if __package__ in (None, ""):
    import importlib
    import pathlib
    import sys

    _HERE = pathlib.Path(__file__).resolve()
    sys.path.insert(0, str(_HERE.parents[1]))  # repo root → `00_shared`
    sys.path.insert(0, str(_HERE.parent))      # this folder → sibling modules
    importlib.import_module("00_shared")

from shared.llm import ask_json
from shared.mcp_tools.tools import BudgetError
from shared.trace import Trace

from search_session import Budget, SearchSession, dispatch
from search_space import Goal, SearchGraph, is_terminal

# The three actions the agent may take. Kept tiny on purpose: a small, closed
# action set is what makes an autonomous loop auditable and is the whole reason
# the search provably terminates (every action either grows the frontier or
# spends budget toward a verdict).
ACTIONS = ("expand", "inspect", "mark_done")

# JSON Schema the model's per-step decision must satisfy. Forcing structure here
# is the same validate-at-the-source discipline as `ask_json` everywhere else:
# we never parse free-form "I'll inspect the runbook" prose into an action.
ACTION_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "action": {"type": "string", "enum": list(ACTIONS)},
        "target": {"type": "string"},      # the node id to act on
        "reason": {"type": "string"},      # one line of justification (for the trace)
    },
    "required": ["action", "target", "reason"],
    "additionalProperties": False,
}


class StopReason(str, Enum):
    """Which stop condition fired — the headline of every run's narration."""

    GOAL_REACHED = "goal_reached"          # terminal predicate satisfied (success)
    BUDGET_EXHAUSTED = "budget_exhausted"  # ran out of steps/tokens (graceful give-up)


@dataclass
class StepRecord:
    """One observed step: the agent's decision, the tool result, the budget after.

    This is the unit the narration and the trace are built from. Keeping the
    model's `reason` next to the harness's `result` makes a printed run read like
    a walkthrough of *why* the agent did each thing and *what the system allowed*.
    """

    n: int
    action: str
    target: str
    reason: str
    result: str
    budget: str


@dataclass
class AgentResult:
    """The outcome of one search run — everything `run.py` narrates and asserts."""

    stop_reason: StopReason
    goal_node: str | None
    best_id: str | None
    best_score: int
    steps: list[StepRecord] = field(default_factory=list)
    session: SearchSession | None = None
    path: str = "observed-loop"  # which integration path produced this run


def build_prompt(session: SearchSession, last_result: str | None = None) -> str:
    """Render the current search state into the prompt the model decides from.

    WHY a compact, typed view: the agent should pick actions from what it has
    *discovered* (the frontier), not from omniscient graph knowledge — that is
    what makes this a real search. We show each node's type and inspect/expand
    flags so the model can target a goal-typed node and avoid re-doing work, but
    we never reveal which node is the answer. `last_result` echoes the previous
    step's outcome so the agent can learn from a no-op/rejection (each call is a
    fresh prompt; it does not otherwise see its own history).

    Shared by both paths so copilot and the in-process loop reason from the same
    state description.
    """
    state, budget, graph = session.state, session.budget, session.graph
    start = graph.node(state.start_id)
    lines = [
        "You are an autonomous search agent navigating a graph of incident "
        "documents to find a goal node.",
        "",
        f"SYMPTOM (start node): {state.start_id} — {start.title if start else '?'}",
        f"GOAL — terminal predicate (ALL must hold): {state.goal.describe()}",
        f"BUDGET: {budget.status()}   (loop halts when steps or tokens run out)",
    ]
    if last_result:
        lines.append(f"LAST STEP RESULT: {last_result}")
    lines += ["", "DISCOVERED NODES (your frontier — act only on these ids):"]
    for kn in session.frontier_rows():
        flags = f"expanded={'y' if kn.expanded else 'n'} inspected={'y' if kn.inspected else 'n'}"
        score = "" if kn.score < 0 else f" constraints_met={kn.score}/3"
        lines.append(f"  - {kn.id:26s} [{kn.type:10s}] {flags}{score}")
    lines += [
        "",
        "ACTIONS (choose exactly ONE):",
        "  expand    <node> — reveal a node's neighbors (cheap; grows the frontier)",
        "  inspect   <node> — read the full body and TEST the terminal predicate (costs tokens)",
        "  mark_done <node> — claim <node> is the goal; allowed ONLY after you inspect it,",
        "                     and the harness still re-verifies the predicate",
        "",
        "Reach the goal with the FEWEST expensive inspects. A node only counts as the",
        "goal if it satisfies every constraint above. Do NOT repeat an action that was a",
        "no-op or rejected last step; if expanding reveals nothing new, INSPECT your most",
        "promising un-inspected node to gather evidence. Pick the single best next action.",
    ]
    return "\n".join(lines)


def run_search(
    start_id: str,
    goal: Goal,
    *,
    budget: Budget | None = None,
    trace: Trace | None = None,
    graph: SearchGraph | None = None,
) -> AgentResult:
    """Run the autonomous search to a terminal state or budget exhaustion (observed loop).

    The loop (the teaching core): build a SearchSession seeded with just the
    symptom, then repeatedly — check the stop conditions, ask the model for one
    action, apply it through the guarded tools, and trace it. It halts when
    `is_terminal` is satisfied (success) or the budget runs out (graceful give-up
    with the best near-miss). Returns an `AgentResult` carrying which stop
    condition fired.

    Args:
        start_id: the symptom node the search starts from.
        goal: the constraint-satisfaction terminal predicate to reach.
        budget: step + token caps (defaults to Budget()); guarantees halting.
        trace: an open Trace to log each step into (optional).
        graph: a prebuilt SearchGraph to reuse (avoids re-indexing across runs).

    WHY model-driven, not a hard-coded BFS: the point of the folder is autonomy —
    the agent must *decide* the next action from partial knowledge. The harness's
    job is only to expose tools, enforce the predicate + budget, and observe.
    """
    budget = budget or Budget()
    session = SearchSession(start_id, goal, budget, graph=graph)

    if trace is not None:
        trace.log_step("input", path="observed-loop", start=start_id, goal=goal.describe(),
                       budget={"max_steps": budget.max_steps, "max_tokens": budget.max_tokens})

    steps: list[StepRecord] = []
    last_result: str | None = None  # echoed into the next prompt for feedback
    stop = StopReason.BUDGET_EXHAUSTED  # default; flipped to GOAL_REACHED on success
    try:
        while True:
            # Stop conditions checked BEFORE spending another step/LLM call.
            if session.is_done():
                stop = StopReason.GOAL_REACHED
                break
            if budget.exhausted():
                stop = StopReason.BUDGET_EXHAUSTED
                break

            # ask_json forces a schema-valid {action,target,reason}; on model
            # confusion it self-repairs against the exact schema errors. The STEP
            # is charged inside the tool layer (SearchSession), so the in-process
            # loop and the copilot-side loop are bounded by the identical cap.
            decision = ask_json(build_prompt(session, last_result), ACTION_SCHEMA)
            action, target = decision["action"], decision["target"]
            reason = decision.get("reason", "")
            result = dispatch(session, action, target)
            last_result = result

            rec = StepRecord(n=budget.used_steps, action=action, target=target,
                             reason=reason, result=result, budget=budget.status())
            steps.append(rec)
            if trace is not None:
                trace.log_step("tool_call", tool=action, target=target, reason=reason,
                               result=result, budget=budget.status())
    except BudgetError as e:
        # Defense-in-depth backstop tripped (should be unreachable in the normal
        # path because our step budget is tighter). Treat as a clean give-up.
        if trace is not None:
            trace.log_step("guardrail", backstop="CorpusTools.max_calls", message=str(e))
        stop = StopReason.BUDGET_EXHAUSTED

    return AgentResult(
        stop_reason=stop,
        goal_node=session.state.goal_node,
        best_id=session.state.best_id,
        best_score=session.state.best_score,
        steps=steps,
        session=session,
        path="observed-loop",
    )


if __name__ == "__main__":
    # Quick single-scenario smoke test (run.py drives the full demo). Run:
    #   uv run python 04_autonomous_search_agent/agent.py
    res = run_search("alert_high_cpu", Goal(domain="cpu"), budget=Budget(max_steps=6))
    print(f"[agent] path={res.path} stop={res.stop_reason.value} goal={res.goal_node} "
          f"best={res.best_id}({res.best_score}/3) steps={len(res.steps)}")
    for s in res.steps:
        print(f"  {s.n}. {s.action} {s.target} -> {s.result[:70]}")
