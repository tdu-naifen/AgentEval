"""run.py — folder 06: the SAME SRE task, two architectures, MEASURED head-to-head.

Purpose: solve one corpus question (the E1342 rare-id root-cause question) twice —
once as a fixed Python pipeline, once as an autonomous tool-driving agent — run each
N times, and print a comparison table over latency, cost, predictability, and
quality, ending in a data-backed conclusion about when to use which.

Interview concept (spec §4): *pipeline vs agent is the highest-frequency
architecture question; here it is made empirical.* The default is a pipeline; you
upgrade to an agent only when the task needs dynamic next-step decisions — and this
run shows, in numbers, what that upgrade costs (predictability + cost + evaluability)
so the choice is evidence, not assertion (§7 cost/latency/correctness).

Where it sits in the loop: a full Ingest→Retrieve→Reason→Validate→Surface pass run
twice, with Surface (the table + per-variant JSONL traces) being the deliverable.

Maps to spec §4 (06_pipeline_vs_agent), §7 (the trade-off at scale), §3.2 (observed
agent loop), §5.1 (teaching-comment convention).

Run:  uv run python 06_pipeline_vs_agent/run.py
"""

from __future__ import annotations

# --- the canonical bootstrap header every folder copies (API.md §1) ---------
# Repo root = parent of this folder. Put it on sys.path so `00_shared` is
# importable, then run its __init__ once to register the clean `shared` alias.
# After this, everything is imported from `shared.*` (or this folder's modules).
import importlib
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
importlib.import_module("00_shared")

# Local modules. Imported as a package so their `from . import common` works; we
# add this folder under a clean name to sys.modules-friendly import below.
import importlib.util  # noqa: E402

_HERE = pathlib.Path(__file__).resolve().parent
# Register this folder as the importable package `pva` (folder name starts with a
# digit, so — like 00_shared — it can't be imported under its real name).
_spec = importlib.util.spec_from_file_location(
    "pva", _HERE / "__init__.py", submodule_search_locations=[str(_HERE)]
)
_pva = importlib.util.module_from_spec(_spec)
sys.modules["pva"] = _pva
_spec.loader.exec_module(_pva)

from pva import common  # noqa: E402
from pva.agent import AGENT_PATH, run_agent  # noqa: E402
from pva.measure import VariantStats, measure_variant  # noqa: E402
from pva.pipeline import run_pipeline  # noqa: E402

# How many times to run EACH variant. WHY small (3): predictability needs N>1 to be
# visible at all, but every run spends real copilot calls — N=3 exposes the agent's
# variance while keeping the whole demo to ~2 minutes and a modest quota (spec §7).
N = 3


def _print_header() -> None:
    """Narrate what the run is about before any numbers — the demo IS the lesson."""
    print("=" * 78)
    print("06 · PIPELINE vs AGENT — same task, two architectures, measured")
    print("=" * 78)
    print(f"Task (golden g002): {common.TASK_QUERY!r}")
    print("  Both variants must produce a cited root cause + fix for this ONE question.")
    print(f"  Each variant is run N={N} times over the SAME prebuilt index.")
    print()
    print("  Pipeline : Python runs FIXED steps  retrieve -> synthesize -> validate")
    print("             (the model gives judgment; the CODE owns the control flow).")
    print("  Agent    : the MODEL drives tools step by step until it marks done")
    print(f"             (path: {AGENT_PATH}).")
    print()


def _fmt_calls(s: VariantStats) -> str:
    """Render the call count as 'median (min..max)' so a constant vs variable cost
    is visible at a glance — the pipeline shows '1 (1..1)', the agent a range."""
    return f"{s.calls_med:g} ({s.calls_min}..{s.calls_max})"


def _print_table(pipe: VariantStats, agent: VariantStats) -> None:
    """Print the four-dimension comparison table — the deliverable of folder 06.

    Columns are the §7 scoping dimensions plus predictability (the agent's hidden
    tax). We print pipeline and agent side by side so each row reads as a direct
    trade-off, not two isolated reports.
    """
    print("-" * 78)
    print("COMPARISON  (median over N runs; spreads show run-to-run variance)")
    print("-" * 78)
    rows = [
        ("metric", "pipeline", "agent", "what it measures"),
        ("latency (s)", f"{pipe.latency_med:g}", f"{agent.latency_med:g}", "wall-clock / run"),
        ("  └ jitter (max-min)", f"{pipe.latency_spread:g}", f"{agent.latency_spread:g}", "latency stability"),
        ("LLM calls", _fmt_calls(pipe), _fmt_calls(agent), "copilot requests = $ (§7)"),
        ("tokens (approx)", f"{pipe.tokens_med}", f"{agent.tokens_med}", "prompt+completion proxy"),
        ("distinct answers", f"{pipe.distinct_signatures}", f"{agent.distinct_signatures}", "predictability (lower=better)"),
        ("consistency", f"{pipe.consistency:.0%}", f"{agent.consistency:.0%}", "share on the modal answer"),
        ("quality (0-1)", f"{pipe.quality_med:g}", f"{agent.quality_med:g}", "graded vs golden g002"),
    ]
    for metric, p, a, note in rows:
        print(f"  {metric:<22} {p:<14} {a:<14} {note}")
    print("-" * 78)


def _print_conclusion(pipe: VariantStats, agent: VariantStats) -> None:
    """State the data-backed verdict — the 金句, grounded in THIS run's numbers.

    WHY compute the multipliers from the live stats rather than hard-code them: the
    conclusion must follow from what just ran, so a reader trusts the claim instead
    of taking it on faith. Guard against divide-by-zero on the (impossible) 0-call
    pipeline so the narration never crashes the demo.
    """
    call_ratio = agent.calls_med / pipe.calls_med if pipe.calls_med else float("inf")
    lat_ratio = agent.latency_med / pipe.latency_med if pipe.latency_med else float("inf")

    print()
    print("CONCLUSION (data-backed)")
    print(f"  • Cost:        agent made ~{call_ratio:.1f}x the LLM calls of the pipeline "
          f"({_fmt_calls(agent)} vs {_fmt_calls(pipe)}).")
    print(f"  • Latency:     agent was ~{lat_ratio:.1f}x slower per run "
          f"({agent.latency_med:g}s vs {pipe.latency_med:g}s).")
    print(f"  • Predictability: pipeline gave {pipe.distinct_signatures} distinct answer(s) "
          f"in {pipe.n} runs; agent gave {agent.distinct_signatures}. "
          f"Fixed call count? pipeline={'yes' if pipe.predictable else 'no'}, "
          f"agent={'yes' if agent.predictable else 'no'}.")
    print(f"  • Quality:     comparable here ({pipe.quality_med:g} vs {agent.quality_med:g}) — "
          "because this task does NOT need dynamic exploration, the agent's extra")
    print("                 spend buys flexibility the task never cashes in.")
    print()
    print("  金句: \"An agent buys flexibility by spending predictability, cost, and")
    print("        evaluability — so I default to a pipeline and pay for an agent only")
    print("        on the steps that genuinely need open-ended exploration.\"")
    print()
    print("  Datadog framing (§7): a fixed enrichment pipeline (parse -> retrieve ->")
    print("  summarize an alert) should stay a pipeline — predictable cost/latency at")
    print("  millions of events; reserve the autonomous investigation agent for the")
    print("  rare open-ended incident where the next step truly isn't known in advance.")
    print("=" * 78)


def main() -> None:
    """Build the shared index once, measure both variants, print the verdict."""
    _print_header()

    # Build the retrieval index ONCE, outside the timed region, so the latency we
    # report reflects control flow — not corpus embedding (common.build_index).
    print("[setup] building shared hybrid index over the corpus (once)…")
    index = common.build_index()
    print(f"[setup] indexed {len(index.docs)} docs; running each variant N={N}×.\n")

    # Pipeline first (cheap, fast) so a reader sees the baseline before the agent.
    print(f"[run] pipeline ×{N} …")
    pipe = measure_variant("pipeline", run_pipeline, index, n=N)
    print(f"[run] agent ×{N} … (more LLM calls — this is the slow part)")
    agent = measure_variant("agent", run_agent, index, n=N)
    print()

    _print_table(pipe, agent)
    _print_conclusion(pipe, agent)

    # Point the reader at the per-variant traces (the spec requires traces for both).
    print("Traces written under 00_shared/traces/ : 06_pipeline-*.jsonl, 06_agent-*.jsonl")


if __name__ == "__main__":
    main()
