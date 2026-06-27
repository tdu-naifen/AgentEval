"""run.py — 02_auto_rag_agent: an auto-RAG agent with progressive disclosure.

Purpose: drive an autonomous SRE agent to solve an incident ("CPU pegged, shards
restarting with E1342 — root cause + safe remediation?") by deciding for itself
what to retrieve and act on, over the six MCP tools the backbone exposes. The
demo proves two things on screen: (1) the agent climbs the progressive-disclosure
ladder (search -> summary -> full doc) and does NOT blindly read every doc, and
(2) the agent guardrails (whitelist, dry-run gate, step cap, terminal mark_done)
hold.

Interview concept: *Context Gathering + LLM-as-Actor, kept on a leash.* This is
the moment you upgrade the fixed RAG pipeline (folder 01) to an agent ONLY at the
"what do I fetch next?" step — and bound that agent with guardrails. Progressive
disclosure is the cost control that makes the autonomy affordable.

Where it sits in the loop: Retrieve+Reason+Act (the agent) and Surface (we
observe + trace every tool call). Ingest/retrieval come from 00_shared; Validate
appears as the dry-run gate; Learn is the JSONL trace this writes.

Maps to spec §4 02_auto_rag_agent and §3.2 (copilot-side loop, observed).

Two integration paths (spec's primary + mandated fallback):
  PRIMARY  — copilot drives its OWN loop over our real MCP server; we observe the
             JSONL tool stream (copilot_mcp_agent.py). This is the honest "agent".
  FALLBACK — if that path can't drive, OUR code runs the same loop in-process via
             ask_json + CorpusTools (observed_agent.py). Same tools, same
             guardrails, same trace. The demo prints WHICH path ran.

Run: uv run python 02_auto_rag_agent/run.py
     uv run python 02_auto_rag_agent/run.py --fallback   # force the fallback path
"""

from __future__ import annotations

# THE import header every folder copies (API.md §1): repo root on sys.path, then
# run 00_shared/__init__ once to register the clean `shared` alias.
import importlib
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
importlib.import_module("00_shared")

from shared.corpus.corpus import doc_index, load_corpus  # noqa: E402
from shared.mcp_tools.tools import ALLOWED_ACTIONS, BudgetError, CorpusTools  # noqa: E402
from shared.trace import start_trace  # noqa: E402

import agent_trace  # noqa: E402
from agent_trace import INCIDENT_QUESTION, AgentRun, analyze, narrate_analysis, narrate_calls  # noqa: E402


def _rule(title: str) -> None:
    """Print a labeled section divider so a run reads like a walkthrough (§5.1)."""
    print(f"\n{'─' * 78}\n{title}\n{'─' * 78}")


def _obtain_run(force_fallback: bool) -> AgentRun:
    """Get an AgentRun from the primary path, falling back when it can't drive.

    The fall-back-not-crash contract (spec §6 / llm.py): the folder must always
    produce a working demo. We try the REAL copilot<->MCP agent first because it
    is the honest article; only if it can't drive do we run the in-process loop.
    """
    if not force_fallback:
        try:
            from copilot_mcp_agent import CopilotMCPUnavailable, run_agent as run_primary

            print("  → attempting PRIMARY path: copilot drives the real MCP tool loop…")
            return run_primary()
        except CopilotMCPUnavailable as e:
            # Expected, recoverable: log why and degrade to the guaranteed path.
            print(f"  → primary path unavailable ({e}); switching to fallback.")
        except Exception as e:  # defensive: never let the demo crash on the primary
            print(f"  → primary path errored ({type(e).__name__}: {e}); switching to fallback.")

    from observed_agent import run_agent as run_fallback

    print("  → running FALLBACK path: in-process observed orchestration…")
    return run_fallback()


def _prove_guardrails_offline() -> None:
    """Deterministically demonstrate the two guardrails a happy-path run may skip.

    WHY this exists: a well-behaved agent might never propose an off-list action or
    blow its budget — but a teaching demo must SHOW those guardrails firing. So we
    exercise them directly on the same CorpusTools logic the agent uses, proving
    the safety properties hold regardless of model behavior (spec §3.2 defense in
    depth). This is not the agent run; it is the guardrail unit-proof beside it.
    """
    t = CorpusTools(max_calls=3)

    # (1) Whitelist refusal — the prompt-injection / scope-creep defense.
    bad = t.propose_action("delete_routing_table", target="prod")
    print(f"  whitelist : propose_action('delete_routing_table') -> ok={bad['ok']} "
          f"(refused; {len(ALLOWED_ACTIONS)} kinds allowed)")
    print(f"              ↳ {bad['message'][:88]}")

    # (2) Step/continue cap — the loop provably halts even if the model never stops.
    capped = CorpusTools(max_calls=2)
    try:
        for _ in range(5):
            capped.search_corpus("disk full", k=1)
    except BudgetError as e:
        print("  step cap  : CorpusTools(max_calls=2) -> BudgetError after 2 calls "
              "(bounded autonomy)")
        print(f"              ↳ {str(e)[:88]}")


def main(argv: list[str]) -> int:
    """Run the agent demo end to end: drive -> observe -> analyze -> trace.

    Prints a narrated trace of the agent's tool calls (progressive disclosure +
    guardrails) and the final answer, and writes a shared.trace JSONL for the
    Surface/Learn folders to consume. Returns a process exit code.
    """
    force_fallback = "--fallback" in argv

    print("=" * 78)
    print("02_auto_rag_agent — autonomous SRE agent over MCP tools")
    print("  Concept: Context Gathering + LLM-as-Actor + progressive disclosure")
    print("=" * 78)
    print(f"\nIncident: {INCIDENT_QUESTION}")
    print("Tools   : search_corpus · get_doc_summary · get_doc · propose_action ·"
          " apply_action_dry_run · mark_done")
    print("Leash   : action whitelist · dry-run gate · step/continue cap · terminal mark_done")

    # Corpus index for per-doc token costing in the analysis (cheap; no model call).
    by_id = doc_index(load_corpus())

    # Open the run trace (Surface/Learn). Context-manager form auto-closes and logs
    # an error step if anything below raises (trace.py).
    with start_trace("auto_rag_agent", query=INCIDENT_QUESTION) as tr:
        tr.log_step("input", goal=INCIDENT_QUESTION, tools=sorted(agent_trace.DISCLOSURE_LEVEL) +
                    ["propose_action", "apply_action_dry_run", "mark_done"])

        _rule("STEP 1 — Drive the agent (it decides what to retrieve and act on)")
        run = _obtain_run(force_fallback)
        print(f"\n  Integration path used: {run.path.upper()}  "
              f"({'real copilot↔MCP loop' if run.path == 'copilot-mcp' else 'in-process observed orchestration'})")

        # Trace every observed tool call as a tool_call step (spec §3.2 / trace.py).
        # Include the agent's stated reasoning when captured, so the trace records
        # not just WHAT tool ran but WHY the agent chose it (the Context-Gathering
        # decision) — the raw material folder 03 scores and folder 06 compares.
        for c in run.calls:
            tr.log_step("tool_call", tool=c.tool, args=c.args, ok=c.ok,
                        disclosure_level=c.disclosure_level, guardrail=c.guardrail,
                        reasoning=c.reasoning or None)

        _rule("STEP 2 — The observed tool loop (each call tagged by disclosure level)")
        narrate_calls(run)

        _rule("STEP 3 — What the trace proves: progressive disclosure + guardrails")
        an = analyze(run, by_id)
        narrate_analysis(an)
        tr.log_step("analysis", n_calls=an.n_calls, level_counts=an.level_counts,
                    read_ids=an.read_ids, tokens_spent=an.tokens_spent,
                    tokens_avoided=an.tokens_avoided, guardrails=an.guardrails_fired)

        _rule("STEP 4 — Guardrail proof (deterministic: the leash, shown firing)")
        _prove_guardrails_offline()

        _rule("STEP 5 — The agent's final answer")
        print(run.final_answer or "(no final answer text captured)")

        # Pull the structured {root_cause, remediation} the agent marked done with.
        done = run.done_result()
        passed = bool(done) and an.level_counts[3] >= 1  # reached done AND read ≥1 full doc
        tr.log_step("output", final_answer=run.final_answer[:500], done_result=done)
        tr.log_step("validation", passed=passed,
                    reason="agent reached mark_done and opened at least one full doc")
        tr.end(passed=passed, path=run.path, n_calls=an.n_calls,
               tokens_avoided=an.tokens_avoided)

    _rule("Trace")
    print(f"  wrote {tr.path}")
    print(f"  summary: path={run.path}  calls={an.n_calls}  full-reads={an.level_counts[3]}  "
          f"tokens_avoided≈{an.tokens_avoided}  guardrails={an.guardrails_fired or '(see proof)'}")
    print("\n金句: \"I start with a pipeline; I only upgrade the 'what do I fetch next' step to an\n"
          "       agent — and I keep that agent on a leash: whitelist, step cap, dry-run, done.\"")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
