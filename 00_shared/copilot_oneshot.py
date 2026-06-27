"""copilot_oneshot.py — the always-works fallback transport to the LLM brain.

Purpose: drive the `copilot` CLI in non-interactive one-shot mode and parse its
JSONL output into plain text. This is the transport the whole repo can fall back
to when the persistent ACP session is unavailable or overkill.

Interview concept: *deterministic, stateless model calls.* One process, one
prompt, one answer, then exit — the simplest possible "call the model" contract,
and the easiest to reason about for cost and reproducibility. Contrast with the
persistent agent loop in copilot_acp.py.

Where it sits in the loop: this is the Reason step's most basic engine. Folders
that "just need one deterministic call" (e.g. an LLM-as-judge rubric score) use
this directly; the facade (llm.py) uses it as the fallback under ACP.

Maps to spec §3.1 (two transports, one facade) and the §6 risk row
"copilot ACP streaming differs from probe -> JSONL fallback".

JSONL shape (discovered empirically on build day, see spikes/):
    {"type":"assistant.message","data":{"content":"<FINAL TEXT>", ...}}
    {"type":"result","usage":{...}}     # terminal line
We extract the LAST assistant.message's data.content — that is copilot's final
answer after any internal tool use.
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass, field

# Allow direct execution (`uv run python 00_shared/copilot_oneshot.py`) for the
# __main__ smoke test AND normal package import. Direct exec has no parent
# package, so the relative import below would fail; bootstrap the alias once.
if __package__ in (None, ""):
    import importlib
    import pathlib
    import sys

    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
    importlib.import_module("00_shared")
    __package__ = "shared"

from ._copilot_env import copilot_env


class CopilotError(RuntimeError):
    """Raised when copilot exits non-zero or yields no assistant text.

    Why its own type: the facade (llm.py) catches this to decide whether to
    fall back to another transport, so it must be distinguishable from bugs.
    """


@dataclass
class OneShotResult:
    """Structured view of a one-shot run — text plus observability metadata.

    Exists so callers (and trace.py) can record token usage and any tool calls
    copilot made internally, not just the final string. `events` keeps the raw
    JSONL so a demo can show copilot's own reasoning/tool loop if it wants to.
    """

    text: str
    usage: dict = field(default_factory=dict)
    events: list[dict] = field(default_factory=list)


def _extract_text(events: list[dict]) -> str:
    """Pull copilot's final answer out of the JSONL event list.

    WHY last-not-first: copilot may emit several assistant.message events when it
    uses tools mid-turn; the final one is the user-facing answer. We also fall
    back to concatenating streaming deltas if (unexpectedly) no full message
    event is present, so we never silently return "" on a valid turn.
    """
    final = None
    for ev in events:
        if ev.get("type") == "assistant.message":
            content = (ev.get("data") or {}).get("content")
            if content:
                final = content  # keep overwriting -> ends on the last one
    if final is not None:
        return final
    # Fallback: stitch streaming deltas if no consolidated message arrived.
    deltas = [
        (ev.get("data") or {}).get("deltaContent", "")
        for ev in events
        if ev.get("type") == "assistant.message_delta"
    ]
    return "".join(deltas)


def ask(prompt: str, *, timeout: float = 120.0, allow_tools: bool = True) -> str:
    """Run one copilot turn and return its final text answer.

    Args:
        prompt: the user/system instruction for this single turn.
        timeout: hard wall-clock cap; copilot is a network call, so we never
            block a demo forever (cost/latency guardrail from spec §7).
        allow_tools: pass --allow-all-tools so copilot can use its built-in
            tools without an interactive permission prompt (demos are headless).

    Returns: copilot's final answer as a string.
    Raises: CopilotError on non-zero exit or empty output (lets the facade fall
        back to another transport).

    Trade-off demonstrated: simplicity/determinism over statefulness. Every call
    is a fresh process with no memory — great for reproducibility, useless when
    you need multi-step context (that is what copilot_acp.py is for).
    """
    return run(prompt, timeout=timeout, allow_tools=allow_tools).text


def run(prompt: str, *, timeout: float = 120.0, allow_tools: bool = True) -> OneShotResult:
    """Like ask() but returns the full OneShotResult (text + usage + events).

    Separated from ask() so the facade can get plain text while tracing code can
    capture usage/tool events from the same run without a second LLM call.
    """
    cmd = ["copilot", "-p", prompt, "--output-format", "json", "--silent"]
    if allow_tools:
        # --allow-all-tools: headless demos can't answer interactive prompts.
        cmd.append("--allow-all-tools")
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            env=copilot_env(),  # inject token so copilot is authenticated
        )
    except subprocess.TimeoutExpired as e:
        raise CopilotError(f"copilot one-shot timed out after {timeout}s") from e

    if proc.returncode != 0:
        # Surface a trimmed stderr so auth/rate errors are diagnosable, but keep
        # it short — stderr can be verbose. The facade treats this as "try ACP".
        err = (proc.stderr or "").strip().splitlines()
        msg = err[0] if err else f"exit code {proc.returncode}"
        raise CopilotError(f"copilot one-shot failed: {msg}")

    # Parse JSONL: one JSON object per line; ignore blank/non-JSON lines so a
    # stray log line never crashes a demo.
    events: list[dict] = []
    for line in proc.stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            continue

    text = _extract_text(events)
    if not text:
        raise CopilotError("copilot one-shot produced no assistant text")

    usage = next(
        (ev.get("usage", {}) for ev in events if ev.get("type") == "result"), {}
    )
    return OneShotResult(text=text, usage=usage, events=events)


if __name__ == "__main__":
    # Smoke test: prove the fallback transport works end to end.
    # Run: uv run python 00_shared/copilot_oneshot.py
    print("[copilot_oneshot] asking for a PONG...")
    out = ask("Reply with exactly the word: PONG")
    print("[copilot_oneshot] answer:", repr(out))
