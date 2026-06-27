"""trace.py — a tiny JSONL trace writer for one demo run (the Surface/Learn lens).

Purpose: record the stages of a run — input -> retrieval -> prompt -> output ->
validation — as one JSON object per line, so a demo's reasoning is inspectable
after the fact without a UI. Optionally mirrors events to Langfuse (the existing
dep) when explicitly enabled, but never requires a running Langfuse.

Interview concept: *observability is a first-class stage, not an afterthought.*
You cannot evaluate, debug, or improve an LLM system you cannot see. A trace turns
an opaque "the agent did something" into an auditable sequence of typed steps —
the raw material for offline eval (folder 03), the safety flywheel (folder 07),
and the pipeline-vs-agent measurement (folder 06).

Where it sits in the loop: Surface (make the run legible) and Learn (the trace is
what later folders score and learn from).

Maps to spec §5 ("Tracing: trace.py writes a JSONL trace per run ... optional
Langfuse passthrough, off by default") and the §3.2 "observe the loop" design.

Trace file shape (one JSON object per line, append-only):
    {"event":"trace_start","trace_id":...,"name":...,"t":...,"meta":{...}}
    {"event":"step","trace_id":...,"step":"retrieval","t":...,"data":{...}}
    ...
    {"event":"trace_end","trace_id":...,"t":...,"duration_s":...}
Step names are free-form, but the convention is the loop stages: "input",
"retrieval", "prompt", "output", "validation" (plus "tool_call" for agent loops).
"""

from __future__ import annotations

import json
import os
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

# Default trace directory: a sibling `traces/` next to this file, so runs from any
# folder land in one predictable place. Override per-trace with `path=`.
_DEFAULT_TRACE_DIR = os.path.join(os.path.dirname(__file__), "traces")


def _json_default(obj: Any) -> str:
    """Fallback serializer so a stray non-JSON value never crashes a trace write.

    Tracing must be best-effort: it observes the run, it must not break it. So we
    coerce anything unusual (a dataclass, a numpy scalar, an object) to its repr
    rather than raising mid-run.
    """
    return repr(obj)


@dataclass
class Trace:
    """An open trace you log steps to, then flush/close.

    Why a class with explicit `log_step`: the demos want to narrate a run as a
    sequence of named stages and have that narration persisted verbatim. Holding
    the file handle + an in-memory copy of the steps lets a `run.py` both stream
    to disk AND print a summary at the end from the same data.

    Buffering: each `log_step` writes immediately (line-buffered) so a crash mid-
    run still leaves a partial, readable trace — the most useful kind when
    debugging. `flush()`/`close()` are idempotent.
    """

    name: str
    trace_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    path: str | None = None
    meta: dict = field(default_factory=dict)
    langfuse: bool = False  # opt-in passthrough; OFF by default (spec §5)

    # internal
    _fh: Any = field(default=None, repr=False)
    _steps: list[dict] = field(default_factory=list, repr=False)
    _t0: float = field(default_factory=time.time, repr=False)
    _lf_trace: Any = field(default=None, repr=False)

    def __post_init__(self) -> None:
        # Resolve the trace path (default dir + trace id) and open it append-only.
        if self.path is None:
            os.makedirs(_DEFAULT_TRACE_DIR, exist_ok=True)
            self.path = os.path.join(_DEFAULT_TRACE_DIR, f"{self.name}-{self.trace_id}.jsonl")
        else:
            os.makedirs(os.path.dirname(os.path.abspath(self.path)) or ".", exist_ok=True)
        self._fh = open(self.path, "a", buffering=1)  # line-buffered
        self._write({"event": "trace_start", "trace_id": self.trace_id,
                     "name": self.name, "t": time.time(), "meta": self.meta})
        if self.langfuse:
            self._maybe_start_langfuse()

    # -- core API --------------------------------------------------------------

    def log_step(self, step: str, data: dict | None = None, **kw: Any) -> None:
        """Record one stage of the run (e.g. 'retrieval', 'prompt', 'validation').

        Args:
            step: the stage name; the loop convention is input/retrieval/prompt/
                output/validation/tool_call, but any label is allowed.
            data: a JSON-able dict of the stage's salient values (the query, the
                retrieved ids, the token count, the validation verdict, ...).
            **kw: convenience extras merged into `data` so callers can write
                `log_step("retrieval", ids=[...], k=5)` without building a dict.

        WHY log structured data, not prose: structured steps are queryable later
        (compute recall@k over many traces, diff two runs) — prose is not.
        """
        record = dict(data or {})
        record.update(kw)
        entry = {"event": "step", "trace_id": self.trace_id, "step": step,
                 "t": time.time(), "data": record}
        self._steps.append(entry)
        self._write(entry)
        if self._lf_trace is not None:
            self._mirror_langfuse(step, record)

    def end(self, **summary: Any) -> None:
        """Write the terminal event with the run duration and an optional summary.

        Separated from close() so a caller can record final metrics (e.g. the
        judge score, pass/fail) on the same line that marks the run complete.
        """
        self._write({"event": "trace_end", "trace_id": self.trace_id,
                     "t": time.time(), "duration_s": round(time.time() - self._t0, 4),
                     "summary": summary})
        self.close()

    def steps(self) -> list[dict]:
        """Return the in-memory step entries (for an end-of-run printed summary)."""
        return list(self._steps)

    # -- io --------------------------------------------------------------------

    def _write(self, obj: dict) -> None:
        if self._fh is None:
            return  # already closed; tracing is best-effort, never fatal
        self._fh.write(json.dumps(obj, default=_json_default) + "\n")

    def flush(self) -> None:
        if self._fh is not None:
            self._fh.flush()

    def close(self) -> None:
        """Close the file handle (idempotent) and flush Langfuse if enabled."""
        if self._fh is not None:
            self._fh.close()
            self._fh = None
        if self._lf_trace is not None:
            try:
                # Langfuse v2/v3 both expose a client flush; guard so a missing
                # method can never break the demo on close.
                client = getattr(self._lf_trace, "client", None) or self._lf_client
                if client is not None and hasattr(client, "flush"):
                    client.flush()
            except Exception:
                pass

    def __enter__(self) -> "Trace":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        # Record an error step if the demo raised, then close cleanly.
        if exc is not None:
            try:
                self.log_step("error", {"type": type(exc).__name__, "message": str(exc)})
            except Exception:
                pass
        self.end()

    # -- optional Langfuse passthrough (opt-in only) ---------------------------

    def _maybe_start_langfuse(self) -> None:
        """Best-effort: open a Langfuse trace if the dep + env are configured.

        WHY optional and silent-on-failure: the spec mandates Langfuse stays OFF
        by default and that no demo requires a running Langfuse. So we only try
        when `langfuse=True` is passed AND the keys exist, and any failure
        degrades to "JSONL only" without a word of noise in the normal path.
        """
        self._lf_client = None
        if not (os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY")):
            return  # not configured -> stay JSONL-only, silently
        try:
            from langfuse import Langfuse

            self._lf_client = Langfuse()
            # Langfuse 3/4 use create_trace_id + spans; keep it minimal and
            # version-tolerant by storing the client and emitting events as spans.
            self._lf_trace = self._lf_client
        except Exception:
            self._lf_trace = None  # any import/version issue -> JSONL only

    def _mirror_langfuse(self, step: str, data: dict) -> None:
        """Mirror one step to Langfuse as a span; never raise on failure."""
        try:
            client = self._lf_client
            if client is None:
                return
            # Use the modern event API if present; this is intentionally lax
            # because Langfuse's API has shifted across major versions and a
            # teaching trace must not be coupled to one of them.
            if hasattr(client, "create_event"):
                client.create_event(name=f"{self.name}:{step}", metadata=data)
        except Exception:
            pass


def start_trace(name: str, *, path: str | None = None, langfuse: bool = False, **meta: Any) -> Trace:
    """Open and return a new Trace. The one-call entry point folders use.

    Example:
        tr = start_trace("rag_demo", query=q)
        tr.log_step("retrieval", ids=[h.doc_id for h in hits], k=5)
        tr.log_step("output", answer=ans)
        tr.end(passed=True)

    Args:
        name: short run label; becomes part of the trace filename.
        path: explicit trace file path (default: 00_shared/traces/<name>-<id>.jsonl).
        langfuse: opt in to Langfuse mirroring (requires keys; off by default).
        **meta: any run-level metadata to record on the trace_start line.
    """
    return Trace(name=name, path=path, langfuse=langfuse, meta=dict(meta))


if __name__ == "__main__":
    # Self-demo: write a tiny trace through the canonical loop stages and read it
    # back. Run: uv run python 00_shared/trace.py
    import tempfile

    p = os.path.join(tempfile.gettempdir(), "agenteval_trace_demo.jsonl")
    if os.path.exists(p):
        os.remove(p)
    tr = start_trace("demo", path=p, query="why is my service pegging CPU")
    tr.log_step("retrieval", ids=["cpu_saturation_runbook", "postmortem_cpu_runaway"], method="hybrid", k=2)
    tr.log_step("prompt", tokens=128)
    tr.log_step("output", answer="Profile hot threads; shed load; roll back the regressing deploy.")
    tr.log_step("validation", passed=True, rung="schema")
    tr.end(passed=True, n_steps=len(tr.steps()))

    print(f"[trace] wrote {p}")
    with open(p) as f:
        for line in f:
            obj = json.loads(line)
            if obj["event"] == "step":
                print(f"  step={obj['step']:11s} data={obj['data']}")
            else:
                print(f"  {obj['event']}: { {k: v for k, v in obj.items() if k not in ('event','trace_id')} }")
