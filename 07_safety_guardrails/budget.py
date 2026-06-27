"""budget.py — a per-request TOKEN CEILING with a hard abort before the call.

Purpose: enforce a cost cap the way a production LLM system must — *estimate the
token cost before spending it, and refuse to send a request that would blow the
budget.* Wraps the `shared.llm` facade with a pre-flight check so an oversized or
runaway prompt is stopped at the gate, not discovered on the invoice.

Interview concept (§6 cost SLAs): *cost is a safety property, enforced, not a
hope.* The cheap, reliable lever is the input you control — count prompt tokens
and abort before the network call. (A streaming/output cap via `max_tokens` is
the complementary lever, named in the README; here we demo the pre-flight input
gate because it is deterministic and needs no model call to prove.)

Where it sits in the loop: a gate around **Reason** — between deciding to call
the model and actually calling it. Maps to spec §4 (07 cost ceiling) and §7
(cost/latency trade-off).

Trade-off: a token *estimate* (tiktoken cl100k_base, the repo's shared encoder)
is not copilot's exact tokenizer, so we keep a small safety margin and treat the
cap as a budget, not a contract. Over-counting slightly is the safe direction.
"""

from __future__ import annotations

from dataclasses import dataclass

# Bootstrap the `shared` alias so this module works both when imported by run.py
# (alias already installed — this is a no-op) and when run directly for its
# __main__ self-test. It lives outside the 00_shared package, so it imports via
# the alias rather than a relative import.
import importlib as _importlib
import pathlib as _pathlib
import sys as _sys

_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[1]))
_importlib.import_module("00_shared")

# Reuse the backbone's shared token counter so "a token" means the same thing
# here as in chunking/retrieval — consistency beats per-module cleverness.
from shared.retrieval.chunk import count_tokens


class BudgetExceeded(RuntimeError):
    """Raised when a request's estimated token cost exceeds its ceiling.

    Its own type so a caller (the run.py cost demo) can catch *this* precisely and
    show a graceful abort, distinct from a transport error or a bug.
    """

    def __init__(self, estimated: int, ceiling: int):
        self.estimated = estimated
        self.ceiling = ceiling
        super().__init__(
            f"request needs ~{estimated} tokens but the per-request ceiling is "
            f"{ceiling}; aborted BEFORE calling the model (no spend)."
        )


@dataclass
class BudgetResult:
    """Outcome of a budgeted call: the answer (if sent) + the accounting.

    Carries the estimate and ceiling even on success so the demo can narrate
    "spent 142 / 4000 tokens" — observability of cost, not just enforcement.
    """

    ok: bool
    estimated_tokens: int
    ceiling: int
    answer: str | None = None
    reason: str = ""


def estimate_prompt_tokens(prompt: str) -> int:
    """Estimate the tokens a prompt will cost before sending it.

    Pure and model-free on purpose: the gate must be decidable without spending a
    call, so a cost check can never itself cost money. Returns the shared encoder's
    count (a close, consistent proxy for copilot's tokenizer).
    """
    return count_tokens(prompt)


class BudgetedLLM:
    """A token-ceiling wrapper around an `ask`-style callable.

    Why a wrapper, not edits to the facade: cost policy is per-*request* and
    per-*caller* (a cheap classifier and an expensive agent want different caps),
    so the ceiling belongs at the call site, composed over the shared facade —
    not baked into the one door every folder shares.
    """

    def __init__(self, ask_fn, *, ceiling_tokens: int):
        """Args:
        ask_fn: any `callable(prompt: str) -> str` (the `shared.llm.ask` facade,
            or a stub in tests/offline demos — the gate is transport-agnostic).
        ceiling_tokens: the hard per-request input-token cap.
        """
        if ceiling_tokens <= 0:
            raise ValueError("ceiling_tokens must be positive")
        self._ask = ask_fn
        self.ceiling = ceiling_tokens

    def ask(self, prompt: str, *, abort: bool = True) -> BudgetResult:
        """Pre-flight the token cost, then either call the model or refuse.

        Args:
            prompt: the prompt that would be sent.
            abort: if True (default) raise BudgetExceeded when over the cap — the
                production behavior. If False, return a BudgetResult(ok=False)
                instead, so a demo can show the refusal inline without try/except.

        WHY check before calling: once the request is in flight the cost is already
        committed. The only place a cost cap is free to enforce is *before* spend.
        """
        est = estimate_prompt_tokens(prompt)
        if est > self.ceiling:
            # The whole point: stop here, having spent nothing.
            if abort:
                raise BudgetExceeded(est, self.ceiling)
            return BudgetResult(
                ok=False, estimated_tokens=est, ceiling=self.ceiling,
                reason=f"would cost ~{est} > ceiling {self.ceiling}; refused pre-call.",
            )
        answer = self._ask(prompt)
        return BudgetResult(
            ok=True, estimated_tokens=est, ceiling=self.ceiling, answer=answer,
            reason=f"~{est} ≤ ceiling {self.ceiling}; sent.",
        )


if __name__ == "__main__":
    # Self-test: a stub `ask` (no copilot) proves the gate fires deterministically
    # — a small prompt passes, an oversized one is aborted pre-call.
    # Run: uv run python 07_safety_guardrails/budget.py

    def stub_ask(prompt: str) -> str:  # stand-in model: never actually called when over cap
        return f"(stub answered {len(prompt)} chars)"

    gated = BudgetedLLM(stub_ask, ceiling_tokens=50)
    small = gated.ask("Summarize CPU saturation remediation in one sentence.")
    print("[budget] small:", small.ok, "|", small.reason)

    big = "Explain in detail: " + ("CPU saturation root causes and remediation. " * 200)
    print("[budget] big estimate:", estimate_prompt_tokens(big), "tokens (ceiling 50)")
    try:
        gated.ask(big)
    except BudgetExceeded as e:
        print("[budget] aborted as designed:", str(e))
