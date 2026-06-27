"""llm.py — the one facade every folder calls to reason with copilot.

Purpose: hide the two transports behind a tiny, stable API —
`ask(prompt) -> str` and `ask_json(prompt, schema) -> dict` — and make
structured output trustworthy via validate -> repair -> retry.

Interview concept: *the model is a swappable dependency behind an interface.*
Folders never import a transport directly; they depend on this facade, so we can
change transports, add caching, or enforce structure in ONE place. `ask_json` is
the "Validate" stage applied to the model's own output: never trust raw LLM text
to be valid JSON — parse, validate against a schema, and give the model a chance
to fix its mistake before failing.

Where it sits in the loop: this IS the Reason step's public door, and `ask_json`
folds a first Validate pass right next to generation (cheap structural checks
belong as close to the source as possible).

Maps to spec §3.1 (two transports, one facade; ACP default, one-shot fallback)
and §5/§6 (validation as a gate; structured output).
"""

from __future__ import annotations

import json
import re

# Allow direct execution (`uv run python 00_shared/llm.py`) for the __main__
# smoke test AND normal package import. Bootstrap the `shared` alias when run
# directly so the relative imports below resolve; no-op when imported normally.
if __package__ in (None, ""):
    import importlib
    import pathlib
    import sys

    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
    importlib.import_module("00_shared")
    __package__ = "shared"

from jsonschema import Draft202012Validator

from . import copilot_acp, copilot_oneshot

# Module-level transport preference. "acp" tries the persistent session first
# and falls back to one-shot; "oneshot" forces the stateless path. Folders that
# want determinism (e.g. an LLM judge) can set this to "oneshot".
_TRANSPORT = "acp"


def set_transport(name: str) -> None:
    """Choose the default transport: 'acp' (default, with fallback) or 'oneshot'.

    Exists so a folder can pin behavior for a whole run without threading a flag
    through every call (e.g. eval folders want stateless, reproducible calls).
    """
    global _TRANSPORT
    if name not in ("acp", "oneshot"):
        raise ValueError("transport must be 'acp' or 'oneshot'")
    _TRANSPORT = name


def ask(prompt: str, *, timeout: float = 120.0, transport: str | None = None) -> str:
    """Single reasoning turn. Returns copilot's answer as text.

    Selection logic (the §3.1 contract): try ACP first because a live session is
    the design's primary path; if ACP can't connect or the turn fails, fall back
    to the always-works one-shot transport so the demo still runs. A caller can
    force a transport with `transport=`.

    WHY fall back rather than raise: the whole repo must run even if ACP behaves
    differently than probed — "every folder runs on the fallback alone" (§6).
    """
    choice = transport or _TRANSPORT
    if choice == "oneshot":
        return copilot_oneshot.ask(prompt, timeout=timeout)
    # Default: ACP-first with graceful fallback.
    try:
        return copilot_acp.ask(prompt, timeout=timeout)
    except copilot_acp.ACPError:
        # ACP unavailable/odd -> use the guaranteed transport. We intentionally
        # do NOT swallow one-shot errors: if BOTH fail, the caller should know.
        return copilot_oneshot.ask(prompt, timeout=timeout)


# --- structured output ------------------------------------------------------


def _extract_json(text: str) -> dict | list | None:
    """Best-effort: pull a JSON object/array out of a model's free-form reply.

    WHY needed: models wrap JSON in prose or ```json fences even when asked not
    to. We try, in order: (1) the whole string, (2) a fenced code block, (3) the
    first balanced {...} or [...] span. Cheap salvage before we spend another
    LLM call on a repair round-trip.
    """
    text = text.strip()
    # (1) Maybe it's already clean JSON.
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    # (2) A ```json ... ``` (or bare ``` ... ```) fenced block.
    fence = re.search(r"```(?:json)?\s*(.+?)```", text, re.DOTALL)
    if fence:
        try:
            return json.loads(fence.group(1).strip())
        except json.JSONDecodeError:
            pass
    # (3) First balanced object/array via a brace/bracket scan.
    for open_ch, close_ch in (("{", "}"), ("[", "]")):
        start = text.find(open_ch)
        if start == -1:
            continue
        depth = 0
        for i in range(start, len(text)):
            if text[i] == open_ch:
                depth += 1
            elif text[i] == close_ch:
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[start : i + 1])
                    except json.JSONDecodeError:
                        break
    return None


def _schema_errors(obj, schema: dict) -> list[str]:
    """Return human-readable validation errors (empty list == valid).

    Returned as strings so we can feed them straight back to the model in the
    repair prompt — telling it exactly what was wrong is far more effective than
    "that was invalid, try again".
    """
    validator = Draft202012Validator(schema)
    return [f"{'/'.join(map(str, e.path)) or '<root>'}: {e.message}" for e in validator.iter_errors(obj)]


def ask_json(
    prompt: str,
    schema: dict,
    *,
    retries: int = 2,
    timeout: float = 120.0,
    transport: str | None = None,
) -> dict:
    """Force structured output: returns a dict validated against `schema`.

    The loop (this is the teaching point): generate -> extract JSON -> validate
    -> on failure, ask the model to REPAIR using the exact errors -> retry up to
    `retries` times. Each rung is cheaper than letting bad structure flow
    downstream, which is the §5/§6 validation-as-a-gate lesson applied to the
    model's own output.

    Args:
        schema: a JSON Schema (Draft 2020-12) the result must satisfy.
        retries: how many repair round-trips to attempt before raising.

    Raises: ValueError if no schema-valid JSON could be obtained — callers treat
        that as a hard validation failure (the gate did its job).

    Trade-off: each retry costs an LLM call (latency + tokens), so we cap it.
    Cheap local salvage (`_extract_json`) runs first to avoid spending a retry on
    a reply that was valid JSON wrapped in prose.
    """
    # Append an explicit instruction so the first attempt is already structured.
    schema_hint = json.dumps(schema)
    current = (
        f"{prompt}\n\n"
        f"Respond with ONLY a single JSON value that conforms to this JSON Schema. "
        f"No prose, no code fences.\nJSON Schema: {schema_hint}"
    )

    last_err = "no attempt made"
    for attempt in range(retries + 1):
        raw = ask(current, timeout=timeout, transport=transport)
        obj = _extract_json(raw)
        if obj is None:
            last_err = "output was not parseable as JSON"
        else:
            errors = _schema_errors(obj, schema)
            if not errors:
                return obj  # success: parsed AND schema-valid
            last_err = "; ".join(errors[:6])  # cap so the repair prompt stays small

        if attempt < retries:
            # Repair prompt: hand the model its own bad output + the precise
            # errors. Concrete feedback fixes most structural mistakes in one go.
            current = (
                f"Your previous response was invalid: {last_err}\n\n"
                f"Previous response:\n{raw}\n\n"
                f"Return corrected JSON that conforms to this JSON Schema. "
                f"Output ONLY the JSON.\nJSON Schema: {schema_hint}"
            )

    raise ValueError(f"ask_json: could not obtain schema-valid JSON after {retries + 1} attempts ({last_err})")


if __name__ == "__main__":
    # Smoke test: trivial text turn + a tiny structured turn.
    # Run: uv run python 00_shared/llm.py
    print("[llm] ask ->", repr(ask("Reply with exactly the word: PONG")))
    sch = {
        "type": "object",
        "properties": {"answer": {"type": "string"}, "confidence": {"type": "number"}},
        "required": ["answer", "confidence"],
    }
    print("[llm] ask_json ->", ask_json("Is the sky blue? Give answer and confidence 0-1.", sch))
