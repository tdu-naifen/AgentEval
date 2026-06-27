"""
Validation rungs for the validation-chain demo (interview notes §2 *Validate*, §5.2, §6).

PURPOSE
    Implement each rung of the validation ladder as an independent, testable function:
        rung 1  schema   — structural validation (JSON Schema)
        rung 1b lint     — cheap semantic lint (ranges, sane windows)
        rung 2  replay   — dry-run the artifact against known-good / known-bad series
        rung 3  judge    — LLM-as-judge scores intent-match (with a heuristic fallback)
    Rung 4 (human) lives in `ladder.py` as a handoff stub.

CONCEPT DEMONSTRATED
    "How do you *trust* an LLM's output?" → a layered chain where each rung is cheaper
    than the failure it prevents downstream. Schema/lint/replay need NO model, so they
    run fast and deterministically; only the judge rung calls the LLM.

WHERE IN THE LOOP
    The *Validate* stage of Ingest → Retrieve → Reason → Validate → Surface → Learn.

The running artifact is a Datadog-style monitor/alert config generated from a natural-
language request — the same shape an SRE tool would synthesize before applying to prod.
"""

from __future__ import annotations

import importlib
import pathlib
import sys
from dataclasses import dataclass, field

# --- Backbone import (canonical header from 00_shared/API.md §1) --------------------
# WHY: folders aren't importable packages; put repo root on the path and run the
# 00_shared __init__ once so the clean `shared` alias is registered.
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
importlib.import_module("00_shared")

import jsonschema  # noqa: E402  (available in the backbone venv; used by ask_json too)


# =============================================================================
# The artifact schema — rung 1's ground truth
# =============================================================================
# WHY a schema first: it is the cheapest possible gate. A malformed artifact can't
# even be replayed, so rejecting it here saves every more-expensive rung below.
MONITOR_SCHEMA: dict = {
    "type": "object",
    "additionalProperties": False,
    "required": ["name", "metric", "comparator", "threshold", "window_minutes", "aggregation"],
    "properties": {
        "name": {"type": "string", "minLength": 1},
        "metric": {"type": "string", "minLength": 1},
        # Only these comparators are executable by our replay engine — anything else
        # is a structural error, not a judgment call.
        "comparator": {"enum": [">", ">=", "<", "<="]},
        "threshold": {"type": "number"},
        "window_minutes": {"type": "integer", "minimum": 1, "maximum": 1440},
        "aggregation": {"enum": ["avg", "max", "min", "sum"]},
    },
}


@dataclass
class RungResult:
    """Outcome of one validation rung.

    WHY a structured result (not a bool): the ladder needs the *errors* to feed back
    into a retry prompt, and the demo needs to print which rung caught what.
    """

    rung: str
    passed: bool
    errors: list[str] = field(default_factory=list)
    detail: str = ""


# =============================================================================
# Rung 1 — schema (structural)
# =============================================================================
def validate_schema(artifact: object) -> RungResult:
    """Validate the artifact against MONITOR_SCHEMA (JSON Schema Draft 2020-12).

    Trade-off: catches format/type errors for almost zero cost, but is blind to whether
    the config actually *does the right thing* — that's what later rungs are for.
    """
    validator = jsonschema.Draft202012Validator(MONITOR_SCHEMA)
    errors = [
        # Render a compact "path: message" so the retry prompt can be specific.
        f"{'/'.join(str(p) for p in e.path) or '<root>'}: {e.message}"
        for e in sorted(validator.iter_errors(artifact), key=lambda e: list(e.path))
    ]
    return RungResult("schema", passed=not errors, errors=errors)


# =============================================================================
# Rung 1b — lint (cheap semantic sanity, still no model)
# =============================================================================
def lint_monitor(artifact: dict) -> RungResult:
    """Flag values that are schema-valid but obviously wrong.

    WHY a separate rung from schema: a threshold of 9999 on a 0-100 percentage metric
    parses fine (it's a number) yet is nonsense. Lint encodes domain rules JSON Schema
    can't express cheaply. Still deterministic and model-free.
    """
    errors: list[str] = []
    metric = str(artifact.get("metric", ""))
    threshold = artifact.get("threshold")

    # Percentage-style metrics (cpu/util/pct) should have thresholds within 0..100.
    looks_pct = any(tok in metric.lower() for tok in ("cpu", "util", "pct", "percent", "memory"))
    if looks_pct and isinstance(threshold, (int, float)) and not (0 <= threshold <= 100):
        errors.append(f"threshold {threshold} out of range 0..100 for percentage metric '{metric}'")

    # A 0-minute or absurdly long window is a misconfiguration even if schema allows it.
    win = artifact.get("window_minutes", 0)
    if isinstance(win, int) and win > 240:
        errors.append(f"window_minutes {win} is unusually long (>4h) — likely a mistake")

    return RungResult("lint", passed=not errors, errors=errors)


# =============================================================================
# Rung 2 — replay / dry-run (behavioural, still no model)
# =============================================================================
def _aggregate(series: list[float], how: str) -> float:
    """Reduce a metric window to a single value the comparator can test."""
    if not series:
        return 0.0
    return {"avg": sum(series) / len(series), "max": max(series), "min": min(series), "sum": sum(series)}[how]


def monitor_fires(artifact: dict, series: list[float]) -> bool:
    """Evaluate whether the monitor would fire on a given metric window.

    This is the 'dry-run' core: we *simulate* the config against data instead of
    applying it to production. WHY: an executable artifact has a checkable ground
    truth (does it fire when it should?), which is stronger than any text metric.
    """
    value = _aggregate(series, artifact["aggregation"])
    t = artifact["threshold"]
    cmp = artifact["comparator"]
    return {">": value > t, ">=": value >= t, "<": value < t, "<=": value <= t}[cmp]


# Replay fixtures: a known-bad window the monitor MUST catch, and a known-good window
# it MUST ignore. These act as unit tests / a regression replay for the generated config.
REPLAY_CASES = {
    "cpu": {
        "bad": [95, 96, 98, 97, 99],   # sustained saturation → must fire
        "good": [20, 35, 28, 40, 31],  # healthy → must stay silent
    },
    "error_rate": {
        "bad": [0.20, 0.25, 0.22, 0.30, 0.28],  # 20-30% errors → must fire
        "good": [0.001, 0.002, 0.0, 0.003, 0.001],  # ~0.1% → must stay silent
    },
}


def replay_check(artifact: dict, case: str) -> RungResult:
    """Dry-run the monitor against the known-bad and known-good series for `case`.

    Fails on a false negative (silent on the bad window) or false positive (fires on
    the healthy window) — the two ways a plausible-looking monitor is operationally wrong.
    """
    fixtures = REPLAY_CASES[case]
    errors: list[str] = []
    if not monitor_fires(artifact, fixtures["bad"]):
        errors.append(f"false negative: did NOT fire on known-bad {case} series (threshold too lax)")
    if monitor_fires(artifact, fixtures["good"]):
        errors.append(f"false positive: fired on known-good {case} series (threshold too sensitive)")
    return RungResult("replay", passed=not errors, errors=errors)


# =============================================================================
# Rung 3 — LLM-as-judge (semantic intent match; the first rung that needs a model)
# =============================================================================
JUDGE_SCHEMA: dict = {
    "type": "object",
    "additionalProperties": False,
    "required": ["approved", "score", "reasoning"],
    "properties": {
        "approved": {"type": "boolean"},
        "score": {"type": "integer", "minimum": 1, "maximum": 5},
        "reasoning": {"type": "string"},
    },
}


def judge_intent(request: str, artifact: dict, *, use_llm: bool = True) -> RungResult:
    """Score whether the config actually matches the *intent* of the request.

    WHY this rung exists: an artifact can pass schema + lint + replay yet still monitor
    the wrong thing (right shape, wrong metric). Only semantic judgment catches that.

    Trade-off: the judge is itself a biased model (see folder 03), so we (a) keep a
    deterministic heuristic fallback and (b) never let the judge OVERRIDE a hard replay
    failure — judgment supplements verifiable checks, it doesn't replace them.
    """
    if use_llm:
        try:
            from shared.llm import ask_json  # local import: no LLM dependency unless used

            verdict = ask_json(
                "You are validating a generated monitoring config against a request.\n"
                f"REQUEST: {request}\nCONFIG: {artifact}\n"
                "Does the config faithfully implement the request's intent (right metric, "
                "sensible direction/threshold)? Score 1-5 and approve only if >=4.",
                JUDGE_SCHEMA,
                transport="oneshot",  # deterministic, stateless — right shape for a judge
                timeout=60.0,
            )
            return RungResult(
                "judge",
                passed=bool(verdict["approved"]),
                errors=[] if verdict["approved"] else [f"judge rejected (score {verdict['score']}): {verdict['reasoning']}"],
                detail=f"llm score={verdict['score']}",
            )
        except Exception as exc:  # noqa: BLE001 — degrade gracefully, never crash the demo
            # WHY catch broadly: copilot latency/quota shouldn't break a teaching run.
            # Fall through to the heuristic and label it so the output stays honest.
            fallback_note = f"(llm judge unavailable: {type(exc).__name__}; using heuristic)"
    else:
        fallback_note = "(heuristic judge)"

    # Heuristic fallback: approve only if the metric token overlaps the request — a
    # crude intent check that still catches "right shape, wrong metric".
    req_tokens = {w.strip(".,%").lower() for w in request.split()}
    metric_tokens = set(str(artifact.get("metric", "")).replace(".", " ").lower().split())
    overlap = req_tokens & metric_tokens
    approved = bool(overlap)
    return RungResult(
        "judge",
        passed=approved,
        errors=[] if approved else ["heuristic: config metric does not match request keywords"],
        detail=f"heuristic overlap={sorted(overlap)} {fallback_note}",
    )
