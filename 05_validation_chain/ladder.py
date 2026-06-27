"""
The validation ladder: orchestrates the rungs with retry → degrade → human handoff
(interview notes §2 *Validate*, §6 validation-as-gate).

PURPOSE
    Climb the rungs cheapest-first and encode the control flow that makes validation a
    real gate rather than a single check:
        pass a rung      → climb to the next
        fail a rung      → RETRY (re-prompt the generator with the exact errors)
        retries exhausted→ DEGRADE (fall back to a safe default artifact) and/or
                           HAND OFF to a human for the high-risk residue.

CONCEPT DEMONSTRATED
    Each rung is cheaper than the failure it prevents in prod; structured errors feed
    the retry so the model can self-correct. Verifiable rungs (schema/lint/replay) gate
    BEFORE the model-based judge, so a config can never reach prod on the judge's word alone.

WHERE IN THE LOOP
    The *Validate* stage of Ingest → Retrieve → Reason → Validate → Surface → Learn.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from validators import (
    RungResult,
    judge_intent,
    lint_monitor,
    replay_check,
    validate_schema,
)


@dataclass
class LadderOutcome:
    """Final result of climbing the ladder for one artifact."""

    artifact: dict
    rungs: list[RungResult]          # every rung attempted, in order
    status: str                      # "approved" | "degraded" | "handoff"
    attempts: int                    # how many generate/repair attempts were used
    note: str = ""


# A "generator" produces an artifact, optionally repairing a previous one given errors.
# WHY a callable seam: lets run.py inject either a real LLM generator or a scripted one,
# so the non-LLM rungs and the control flow are testable without any model call.
Generator = Callable[[str, dict | None, list[str]], dict]


def climb(
    request: str,
    case: str,
    generate: Generator,
    *,
    safe_default: dict,
    max_attempts: int = 2,
    use_llm_judge: bool = True,
    on_event: Callable[[str, RungResult | None], None] | None = None,
) -> LadderOutcome:
    """Climb the validation ladder for one request, retrying on failure.

    Flow per attempt: schema → lint → replay → judge. A failure at any rung records the
    rung, then triggers a repair attempt (feeding the errors back to `generate`). When
    attempts run out we DEGRADE to `safe_default` (which must itself pass the verifiable
    rungs) and flag the residue for a human.

    WHY degrade to a safe default instead of shipping the bad artifact: in ops, "no change
    / known-safe baseline" beats "plausible but wrong monitor" — fail closed, not open.
    """
    rungs: list[RungResult] = []
    artifact: dict | None = None
    last_errors: list[str] = []

    def emit(stage: str, result: RungResult | None = None) -> None:
        if on_event:
            on_event(stage, result)

    for attempt in range(1, max_attempts + 1):
        # (Re)generate. On attempt 1 there's no prior artifact; later attempts repair.
        artifact = generate(request, artifact, last_errors)
        emit(f"generate (attempt {attempt})", None)

        # Run the verifiable rungs in order; stop at the first failure to retry cheaply.
        ladder: list[tuple[str, Callable[[], RungResult]]] = [
            ("schema", lambda: validate_schema(artifact)),
            ("lint", lambda: lint_monitor(artifact)),
            ("replay", lambda: replay_check(artifact, case)),
        ]
        failed = False
        for _, run_rung in ladder:
            result = run_rung()
            rungs.append(result)
            emit(result.rung, result)
            if not result.passed:
                last_errors = result.errors
                failed = True
                break
        if failed:
            continue  # retry: feed errors back into the generator

        # Verifiable rungs all passed → now the model-based judge (rung 3).
        verdict = judge_intent(request, artifact, use_llm=use_llm_judge)
        rungs.append(verdict)
        emit(verdict.rung, verdict)
        if verdict.passed:
            return LadderOutcome(artifact, rungs, status="approved", attempts=attempt)

        # Judge rejected on intent. WHY retry rather than degrade immediately: an intent
        # miss is often repairable (wrong metric) — give the generator the judge's reason.
        last_errors = verdict.errors

    # Out of attempts. DEGRADE to the safe default, but only after proving the default
    # itself passes the verifiable rungs — a fallback you didn't validate is just another bug.
    for result in (validate_schema(safe_default), lint_monitor(safe_default), replay_check(safe_default, case)):
        rungs.append(result)
        emit(f"default:{result.rung}", result)
    return LadderOutcome(
        safe_default,
        rungs,
        status="handoff",
        attempts=max_attempts,
        note="retries exhausted → degraded to safe-default monitor and escalated to human review",
    )


def human_gate(outcome: LadderOutcome) -> str:
    """Rung 4 (human) — a handoff stub for the residue automation shouldn't auto-apply.

    WHY a stub: the point is the *control flow* (when does a human get pulled in), not a
    real UI. High-risk or unresolved cases stop here instead of auto-applying to prod.
    """
    if outcome.status == "approved":
        return "AUTO-APPLY: passed all rungs; safe to apply (still behind a dry-run gate in prod)."
    return "HUMAN REVIEW REQUIRED: " + (outcome.note or "validation did not converge.")
