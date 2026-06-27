"""
05_validation_chain — demo: how do you TRUST an LLM's output? (interview notes §2, §6)

Run:  uv run python 05_validation_chain/run.py

WHAT THIS SHOWS
    A generated Datadog-style monitor config climbs a validation ladder, cheapest rung
    first: schema → lint → replay(dry-run) → LLM-judge → human. We deliberately drive
    three scenarios to expose the *control flow*, not just the checks:
        A. happy path        — a good config sails through to AUTO-APPLY.
        B. retry → repair    — a config fails an early rung, the exact errors are fed
                               back to the generator, and the repaired config passes.
        C. degrade → handoff — a config keeps failing; retries exhaust; we fall back to
                               a validated safe-default monitor and escalate to a human.

WHY IT MATTERS (the interview point)
    Each rung is cheaper than the failure it prevents in production. The verifiable rungs
    (schema/lint/replay) gate BEFORE the model-based judge, so nothing reaches prod on a
    biased judge's word alone. "Dry-run before apply" is the operational spine.

WHERE IN THE LOOP
    The *Validate* stage of Ingest → Retrieve → Reason → Validate → Surface → Learn.

This file uses SCRIPTED generators so the demo is fast, deterministic, and needs no LLM
for the structural rungs (the generator seam in run.py is where a real copilot generator
could be injected). The judge rung calls copilot with a heuristic fallback; pass
--no-llm-judge for a fully deterministic, zero-copilot run.
"""

from __future__ import annotations

import argparse
import importlib
import pathlib
import sys

# --- Backbone import (canonical header from 00_shared/API.md §1) --------------------
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
importlib.import_module("00_shared")

from shared.trace import start_trace  # noqa: E402

from ladder import climb, human_gate  # noqa: E402
from validators import RungResult  # noqa: E402


# =============================================================================
# Scenario fixtures — scripted generators
# =============================================================================
# A "generator" returns an artifact; on a repair call it gets (request, prev, errors).
# WHY scripted: it makes the ladder's control flow deterministic and model-free to teach,
# while still exercising the real validators. run.py is the seam where a real LLM
# generator could be injected instead (see --llm-generate for the first attempt).

# A correct CPU monitor — passes every rung.
GOOD_CPU = {
    "name": "High CPU saturation",
    "metric": "system.cpu.user",
    "comparator": ">",
    "threshold": 90,
    "window_minutes": 5,
    "aggregation": "avg",
}

# A safe, conservative default we degrade to when generation won't converge.
# It must itself pass schema/lint/replay — the ladder re-checks it before trusting it.
SAFE_DEFAULT_CPU = {
    "name": "CPU saturation (conservative default)",
    "metric": "system.cpu.user",
    "comparator": ">",
    "threshold": 85,
    "window_minutes": 10,
    "aggregation": "avg",
}


def gen_happy(request, prev, errors):
    """Always returns a correct config — scenario A."""
    return dict(GOOD_CPU)


def gen_retry_then_fix(request, prev, errors):
    """First attempt is schema-broken; once errors come back, returns a valid config.

    Demonstrates retry→repair: the generator 'reads' the validation errors (it receives
    them) and corrects course. WHY threshold 130 first: it's a lint/replay-relevant bug
    plus a bad comparator, so an early rung trips before we ever reach the judge.
    """
    if not errors:
        # Attempt 1: wrong direction AND an out-of-range threshold for a % metric.
        return {
            "name": "cpu alert",
            "metric": "system.cpu.user",
            "comparator": "<",      # wrong direction → replay false-negative
            "threshold": 130,        # out of 0..100 → lint failure (caught first)
            "window_minutes": 5,
            "aggregation": "avg",
        }
    # Attempt 2 (repair): fixed to the known-good config.
    return dict(GOOD_CPU)


def gen_never_converges(request, prev, errors):
    """Keeps producing a replay-failing config — forces degrade→handoff (scenario C).

    The config is schema- and lint-valid but operationally wrong (threshold so high it
    never fires on the known-bad window). WHY this case: it shows a config that LOOKS
    fine but fails the behavioural dry-run, and that retries can't always save it.
    """
    return {
        "name": "cpu alert (too lax)",
        "metric": "system.cpu.user",
        "comparator": ">",
        "threshold": 100,    # never exceeded → replay false-negative every time
        "window_minutes": 5,
        "aggregation": "avg",
    }


# =============================================================================
# Pretty printing
# =============================================================================
def _mark(passed: bool) -> str:
    return "✓ PASS" if passed else "✗ FAIL"


def run_scenario(title: str, request: str, generate, *, safe_default, use_llm_judge: bool, tr) -> None:
    """Climb the ladder for one scenario and narrate every rung."""
    print(f"\n{'=' * 72}\n{title}\n{'-' * 72}\nrequest: {request!r}")

    steps: list[str] = []

    def on_event(stage: str, result: RungResult | None) -> None:
        # Narrate as the ladder climbs so the demo reads like a walkthrough.
        if result is None:
            print(f"  · {stage}")
            steps.append(stage)
            return
        line = f"  [{result.rung:<6}] {_mark(result.passed)}"
        if result.detail:
            line += f"  ({result.detail})"
        print(line)
        for err in result.errors:
            print(f"            ↳ {err}")
        steps.append(f"{result.rung}:{'pass' if result.passed else 'fail'}")

    outcome = climb(
        request,
        case="cpu",
        generate=generate,
        safe_default=safe_default,
        max_attempts=2,
        use_llm_judge=use_llm_judge,
        on_event=on_event,
    )

    print(f"\n  → status: {outcome.status.upper()}  (attempts: {outcome.attempts})")
    print(f"  → {human_gate(outcome)}")
    tr.log_step(
        "validation",
        scenario=title,
        status=outcome.status,
        attempts=outcome.attempts,
        rungs=steps,
        final_artifact=outcome.artifact,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Validation-chain demo")
    parser.add_argument("--no-llm-judge", action="store_true", help="use the heuristic judge only (no copilot calls)")
    args = parser.parse_args()
    use_llm_judge = not args.no_llm_judge

    print(__doc__)
    print(f"LLM judge: {'ON (copilot, heuristic fallback)' if use_llm_judge else 'OFF (heuristic only)'}")

    tr = start_trace("validation_chain")
    request = "Alert me when CPU is saturated (sustained high CPU on a host)."

    # A. happy path → AUTO-APPLY
    run_scenario("SCENARIO A — happy path (passes every rung)", request, gen_happy,
                 safe_default=SAFE_DEFAULT_CPU, use_llm_judge=use_llm_judge, tr=tr)

    # B. retry → repair (early rung fails, errors fed back, repaired config passes)
    run_scenario("SCENARIO B — failure → retry → repair", request, gen_retry_then_fix,
                 safe_default=SAFE_DEFAULT_CPU, use_llm_judge=use_llm_judge, tr=tr)

    # C. degrade → human handoff (never converges → safe default + escalate)
    run_scenario("SCENARIO C — retries exhausted → degrade → human handoff", request, gen_never_converges,
                 safe_default=SAFE_DEFAULT_CPU, use_llm_judge=use_llm_judge, tr=tr)

    tr.end(scenarios=3)
    print(f"\n{'=' * 72}")
    print("TAKEAWAY: schema/lint/replay are cheap, deterministic gates that run BEFORE the")
    print("LLM judge — so a config reaches prod only after passing verifiable checks, and a")
    print("config that won't validate fails CLOSED to a safe default + human, never open.")
    print(f"trace: {tr.path}")


if __name__ == "__main__":
    main()
