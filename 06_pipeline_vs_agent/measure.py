"""measure.py — run each architecture N times and aggregate the four dimensions.

Purpose: the head-to-head harness. It runs a variant (pipeline or agent) N times
over the SAME task and index, capturing latency, LLM-call/token cost, the answer
signature (for predictability), and the golden-set quality score — then reduces
the N runs to the row that goes in the comparison table.

Interview concept (spec §4, §7): *make the architecture trade-off data-backed.*
The claim "agent buys flexibility by spending predictability + cost + evaluability"
is only credible if you measure all four on the same task. This module is the
instrument; run.py prints what it produces.

Where it sits in the loop: Surface/Learn — it turns two opaque "it answered" runs
into comparable metrics, exactly what trace.py enables.

Maps to spec §4 (measured head-to-head) and §7 (cost / latency / correctness, plus
predictability as the agent's hidden tax).
"""

from __future__ import annotations

import statistics
import time
from dataclasses import dataclass, field

from shared.trace import start_trace

from . import common
from .common import Answer, LLMMeter


@dataclass
class RunResult:
    """One single execution of a variant — the raw record before aggregation.

    Holding latency, cost, the graded quality, and the answer signature together
    per run is what lets `aggregate` compute both central tendency (median) and
    spread (the predictability metric) from the same N samples.
    """

    latency_s: float
    n_calls: int
    total_tokens: int
    quality: float
    signature: tuple[str, ...]
    answer: Answer


@dataclass
class VariantStats:
    """Aggregate of N runs of ONE variant — exactly one row of the table.

    `distinct_signatures` is the predictability headline: how many *different*
    cited-source answers the N runs produced. 1 == perfectly consistent; >1 means
    the architecture gave different answers to the identical question.
    """

    name: str
    n: int
    latency_med: float
    latency_spread: float  # max-min wall-clock across runs (jitter)
    calls_med: float
    calls_min: int
    calls_max: int
    tokens_med: int
    quality_med: float
    distinct_signatures: int
    consistency: float  # fraction of runs sharing the most common signature
    runs: list[RunResult] = field(default_factory=list)

    @property
    def predictable(self) -> bool:
        """A variant is 'predictable' when every run agreed (one signature) AND
        spent the same number of calls — the property a pipeline has by design."""
        return self.distinct_signatures == 1 and self.calls_min == self.calls_max


def measure_variant(name: str, fn, index, *, n: int) -> VariantStats:
    """Run `fn(index, meter, trace)` N times and aggregate into a table row.

    WHY N>1 is the whole point: predictability cannot be measured from a single
    run. Running the identical task N times exposes the agent's run-to-run variance
    (different paths, different call counts, sometimes different answers) versus the
    pipeline's repeat-identical behavior — the §7 reliability dimension made visible.

    Args:
        name: "pipeline" or "agent" (labels the row and the trace files).
        fn: run_pipeline or run_agent — same signature, swappable control flow.
        index: the shared prebuilt retriever (built once, outside the timed region).
        n: number of repetitions (kept small to stay economical with copilot calls).

    Returns: a VariantStats with medians, spreads, and the predictability counts.
    """
    runs: list[RunResult] = []
    for i in range(n):
        meter = LLMMeter()  # fresh per run: isolates THIS run's call/token spend
        # One trace per run so each architecture's loop is independently inspectable
        # (the spec requires traces for both variants).
        tr = start_trace(f"06_{name}", path=None, variant=name, run=i, task=common.TASK_QUERY)
        t0 = time.perf_counter()  # wall-clock around ONLY the control flow, not warm-up
        answer = fn(index, meter, tr)
        latency = time.perf_counter() - t0
        grade = common.grade(answer)
        tr.end(passed=grade["score"] >= 0.66, score=grade["score"], n_calls=meter.n_calls)
        runs.append(
            RunResult(
                latency_s=round(latency, 3),
                n_calls=meter.n_calls,
                total_tokens=meter.total_tokens,
                quality=grade["score"],
                signature=answer.signature,
                answer=answer,
            )
        )

    return _aggregate(name, runs)


def _aggregate(name: str, runs: list[RunResult]) -> VariantStats:
    """Reduce N RunResults to one VariantStats (medians + spread + consistency).

    Median (not mean) for latency/calls so a single slow copilot call — pure
    network jitter, not an architectural property — doesn't distort the row. The
    spread fields (latency max-min, calls min/max, distinct signatures) ARE the
    architectural property we want to surface, so they are reported separately.
    """
    latencies = [r.latency_s for r in runs]
    calls = [r.n_calls for r in runs]
    tokens = [r.total_tokens for r in runs]

    # Predictability: count distinct answer fingerprints and the dominant share.
    sig_counts: dict[tuple, int] = {}
    for r in runs:
        sig_counts[r.signature] = sig_counts.get(r.signature, 0) + 1
    dominant = max(sig_counts.values())

    return VariantStats(
        name=name,
        n=len(runs),
        latency_med=round(statistics.median(latencies), 3),
        latency_spread=round(max(latencies) - min(latencies), 3),
        calls_med=statistics.median(calls),
        calls_min=min(calls),
        calls_max=max(calls),
        tokens_med=int(statistics.median(tokens)),
        quality_med=round(statistics.median([r.quality for r in runs]), 3),
        distinct_signatures=len(sig_counts),
        consistency=round(dominant / len(runs), 3),
        runs=runs,
    )
