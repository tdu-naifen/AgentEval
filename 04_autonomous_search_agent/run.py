"""run.py — autonomous search agent: tools + a goal, act until a TERMINAL STATE.

Purpose: the runnable demo for folder 04. It drives an autonomous agent over a
bounded state space (the corpus-as-graph) twice and narrates each run: a SUCCESS
run that reaches the terminal predicate, and a BUDGET-EXHAUSTION run that gives
up cleanly and reports best-so-far. Both use the SAME tools, terminal predicate,
and budget — only the start symptom and goal differ — so the contrast isolates
exactly one variable: whether a goal is reachable within budget.

Interview concept (spec §4): *autonomy is only safe with a stop condition.* The
model decides each next action; we provide the tools (`expand`/`inspect`/
`mark_done`), the explicit terminal predicate (`search_space.is_terminal`), and
the budget (step + token caps) that make the loop PROVABLY halt — then we observe
and trace every step. This is the folder-02 agent upgraded with a crisp goal and
a halting guarantee. Tie-in: a Datadog auto-investigation that explores telemetry
hop by hop until it pins a root cause OR hits its budget and hands a human the
best lead it found.

Where it sits in the loop: Reason/Act (the agent) wrapped by Validate (the
terminal predicate) and Surface (the narrated trace).

Integration (two paths behind one observation/trace model; see README):
  - PRIMARY — real copilot<->MCP (`copilot_mcp_agent.py` + `search_mcp_server.py`):
    copilot drives its OWN loop over our folder-local MCP search tools; we observe
    by parsing its `-p --output-format json` JSONL. Used by default when copilot
    is available.
  - FALLBACK — in-process observed loop (`agent.run_search`): our code asks
    `shared.llm.ask_json` for each next action and applies it to the SAME tools.
    Forced with `--fallback`; also used automatically if the primary path can't
    drive. Both call the identical tool logic in `search_session.py`.
The demo prints which path ran for each scenario so the screen is always honest.

Run: uv run python 04_autonomous_search_agent/run.py            (primary, ~1-2 min)
     uv run python 04_autonomous_search_agent/run.py --fallback (deterministic)
Maps to spec §4 (04_autonomous_search_agent), §3.2 (observed loop), §7 (cost).
"""

# --- canonical bootstrap header (every folder copies this; see API.md §1) ----
import importlib
import pathlib
import sys

# Repo root = parent of this folder. Put it on sys.path so `00_shared` imports…
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
# …and this folder so the sibling modules (search_space, agent, …) import by name.
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
importlib.import_module("00_shared")  # registers the clean `shared` alias

# From here on, the clean alias + this folder's own modules.
from shared.trace import start_trace

import copilot_mcp_agent
from agent import AgentResult, StopReason, run_search
from search_session import Budget
from search_space import Goal, SearchGraph, is_terminal

# --- presentation helpers -----------------------------------------------------

RULE = "=" * 78
THIN = "-" * 78


def _print_header(title: str, goal: Goal, start: str, budget: Budget) -> None:
    """Print the contract of a run UP FRONT: symptom, terminal predicate, budget.

    WHY print this before the run: the whole lesson is that we define the stop
    condition and the cost ceiling *before* letting the model drive. Showing them
    first makes the narration a check against a stated contract, not a surprise.
    """
    print(f"\n{RULE}\n{title}\n{RULE}")
    print(f"  Symptom (start node) : {start}")
    print(f"  Terminal predicate   : is_terminal(node) ⇔ {goal.describe()}")
    print(f"  Budget (halts on)    : max_steps={budget.max_steps}, "
          f"max_tokens={budget.max_tokens}")
    print(f"  Tools the agent drives: expand(node) · inspect(node) · mark_done(node)")
    print(THIN)


def _narrate(result: AgentResult) -> None:
    """Print the step-by-step walkthrough + which integration path produced it.

    Each line is one observed step: the agent's chosen action and its own reason,
    then the harness's result and the running budget — so a reader sees the search
    advance and the guardrails act, in order, whichever path drove the loop.
    """
    print(f"  Integration path used: {result.path.upper()}")
    for s in result.steps:
        head = f"  step {s.n}: {s.action.upper()}"
        print(f"{head} {s.target}".rstrip())
        if s.reason:
            print(f"          why: {s.reason.strip()[:96]}")
        print(f"          ⇒ {s.result}")
        if s.budget:
            print(f"          [{s.budget}]")
    print(THIN)


def _verdict(result: AgentResult, graph: SearchGraph, goal: Goal) -> None:
    """Print the headline outcome: which stop condition fired and what it means.

    The two stop conditions are the point of the folder, so we state explicitly
    which one ended the run — success = predicate satisfied; budget exhaustion =
    clean give-up with the best near-miss (the lead a human would pick up).
    """
    if result.stop_reason is StopReason.GOAL_REACHED:
        doc = graph.node(result.goal_node) if result.goal_node else None
        print(f"  STOP CONDITION: ✅ GOAL REACHED — terminal predicate satisfied.")
        print(f"  Goal node     : {result.goal_node}"
              + (f" — {doc.title}" if doc else ""))
        print(f"  Took          : {len(result.steps)} steps. "
              f"The harness verified is_terminal(node) before accepting mark_done.")
    else:
        print(f"  STOP CONDITION: ⛔ BUDGET EXHAUSTED — the loop halted itself (provably).")
        if result.best_id is not None:
            doc = graph.node(result.best_id)
            print(f"  Best-so-far   : {result.best_id}"
                  + (f" — {doc.title}" if doc else "")
                  + f"  ({result.best_score}/3 constraints)")
            # Show WHY the best near-miss is not the goal — the missing constraint.
            if doc is not None:
                v = is_terminal(doc, goal)
                print(f"  Why not goal  : {v.reasons()} "
                      f"(closest lead; a human picks this up).")
        else:
            print(f"  Best-so-far   : (nothing inspected) — agent never gathered evidence.")
        print(f"  Took          : {len(result.steps)} steps — gave up cleanly, no crash.")
    print(RULE)


# --- the path selector --------------------------------------------------------


def _drive(start: str, goal: Goal, budget: Budget, *, graph: SearchGraph,
           trace, force_fallback: bool) -> AgentResult:
    """Drive one scenario: try the PRIMARY copilot<->MCP path, fall back to observed.

    The fall-back-not-crash philosophy of the whole repo (spec §6): the primary
    path is the honest "copilot really drives the tools" demo, but if copilot is
    offline or its MCP/flags drift on a newer CLI, we run the identical loop
    in-process so the demo always works. Both paths enforce the same budget and
    terminal predicate in the tool layer.
    """
    if not force_fallback:
        try:
            res = copilot_mcp_agent.run_agent(start, goal, budget=budget, graph=graph)
            # Mirror the observed steps into the shared trace (the primary path
            # captures them post-hoc from copilot's JSONL rather than live).
            if trace is not None:
                trace.log_step("input", path=res.path, start=start, goal=goal.describe(),
                               budget={"max_steps": budget.max_steps,
                                       "max_tokens": budget.max_tokens})
                for s in res.steps:
                    trace.log_step("tool_call", tool=s.action, target=s.target,
                                   reason=s.reason, result=s.result, budget=s.budget)
            return res
        except copilot_mcp_agent.CopilotMCPUnavailable as e:
            print(f"  [primary copilot<->MCP path unavailable: {e}; using observed loop]")
    # Fallback (or forced): the in-process observed loop over the same tools.
    return run_search(start, goal, budget=budget, trace=trace, graph=graph)


# --- the demo -----------------------------------------------------------------


def main(force_fallback: bool = False) -> None:
    """Drive both scenarios and narrate them under one trace.

    The two runs share machinery and differ only in (start, goal): the CPU goal
    is reachable within budget (success), the disk goal is not (budget
    exhaustion). Running both back-to-back is the empirical proof that the SAME
    autonomous loop both succeeds and fails *safely*.
    """
    graph = SearchGraph()  # built once; reused across runs (avoids re-indexing)

    # Pre-flight honesty check: assert the two scenarios really are reachable /
    # unreachable, so the demo's success and budget-exhaustion are not contrived.
    cpu_goal, disk_goal = Goal(domain="cpu"), Goal(domain="disk")
    assert graph.reachable_goal_exists("alert_high_cpu", cpu_goal)
    assert not graph.reachable_goal_exists("alert_disk_full", disk_goal)

    print(RULE)
    print("FOLDER 04 — AUTONOMOUS SEARCH AGENT (tools + goal → act until terminal)")
    print(RULE)
    print("The model picks each next action; we own the terminal predicate + budget")
    print("so the loop PROVABLY halts. Two runs, same machinery: one reaches the")
    print("goal, one exhausts its budget and gives up cleanly with a best lead.")
    print(f"Mode: {'FALLBACK (observed in-process loop)' if force_fallback else 'PRIMARY (copilot<->MCP, falls back if needed)'}")

    with start_trace("autonomous_search", folder="04_autonomous_search_agent",
                     mode="fallback" if force_fallback else "primary") as tr:
        # --- Scenario A: SUCCESS — goal reachable within budget ---------------
        tr.log_step("scenario", name="success", start="alert_high_cpu", domain="cpu")
        budget_a = Budget(max_steps=7, max_tokens=6000)
        _print_header("SCENARIO A — SUCCESS RUN  (CPU root-cause search)",
                      cpu_goal, "alert_high_cpu", budget_a)
        result_a = _drive("alert_high_cpu", cpu_goal, budget_a, graph=graph,
                          trace=tr, force_fallback=force_fallback)
        _narrate(result_a)
        _verdict(result_a, graph, cpu_goal)
        tr.log_step("scenario_result", name="success", path=result_a.path,
                    stop=result_a.stop_reason.value, goal=result_a.goal_node,
                    steps=len(result_a.steps))

        # --- Scenario B: BUDGET EXHAUSTION — goal unreachable -----------------
        tr.log_step("scenario", name="budget_exhaustion", start="alert_disk_full", domain="disk")
        budget_b = Budget(max_steps=6, max_tokens=6000)
        _print_header("SCENARIO B — BUDGET-EXHAUSTION RUN  (disk root-cause search; no goal exists)",
                      disk_goal, "alert_disk_full", budget_b)
        result_b = _drive("alert_disk_full", disk_goal, budget_b, graph=graph,
                          trace=tr, force_fallback=force_fallback)
        _narrate(result_b)
        _verdict(result_b, graph, disk_goal)
        tr.log_step("scenario_result", name="budget_exhaustion", path=result_b.path,
                    stop=result_b.stop_reason.value, best=result_b.best_id,
                    best_score=result_b.best_score, steps=len(result_b.steps))

        # Both stop conditions demonstrated → the autonomy lesson is complete.
        tr.end(passed=True,
               success_stop=result_a.stop_reason.value,
               exhaustion_stop=result_b.stop_reason.value)

    # --- the takeaway, stated plainly (the README's 金句 in one line) ---------
    print("\nTAKEAWAY")
    print(THIN)
    print("  Autonomy is only safe with a stop condition. We defined the terminal")
    print("  predicate and the budget BEFORE letting the model drive — so the loop")
    print("  either reaches the goal or halts itself and reports its best lead.")
    print("  Same agent, two outcomes, both safe. (Trace written under 00_shared/traces/.)")


if __name__ == "__main__":
    # `--fallback` forces the deterministic in-process loop (skips copilot) — handy
    # for a fast, offline, reproducible run. Default tries the copilot<->MCP path.
    main(force_fallback="--fallback" in sys.argv)
