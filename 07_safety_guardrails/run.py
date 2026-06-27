"""run.py — folder 07: safety & ops as first-class design, and the safety flywheel.

Purpose: a narrated walkthrough of four safety guardrails, each runnable and each
mapping to a real production concern:
  1. PII redaction at INGEST — scrub the corpus's PII-bearing docs before any text
     reaches the model (privacy: minimize at the boundary).
  2. Prompt-injection defense — retrieve the planted untrusted doc, show a naive
     prompt is hijackable, then neutralize it with instruction/data separation AND
     a tool whitelist (defense in depth).
  3. Cost ceiling — a per-request token cap that aborts an oversized request before
     any spend.
  4. The safety flywheel — every escaped failure becomes a PERMANENT regression case
     in golden.jsonl; fix the guardrail; re-test; the rule set only grows.

Interview concept: *safety isn't a switch, it's a flywheel* (spec §4 folder 07,
§6 in full). Where it sits in the loop: this folder touches every stage — Ingest
(redact), Retrieve/Reason/Act (injection), Reason (cost), and Learn (flywheel).

Run: uv run python 07_safety_guardrails/run.py   (~1–2 min; one copilot call)
It writes a JSONL trace to 00_shared/traces/ and APPENDS safety regression rows to
the shared 00_shared/corpus/golden.jsonl (idempotent: guarded by stable id prefix).

Maps to spec §4 (07_safety_guardrails), §5.1 (teaching-comment convention), §6.

Import header (the canonical bootstrap every folder copies; see API.md §1):
"""

from __future__ import annotations

import importlib
import pathlib
import sys

# Repo root = parent of this folder. Put it on sys.path so `00_shared` is
# importable, then run its __init__ once to register the clean `shared` alias.
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
importlib.import_module("00_shared")

# Backbone (via the alias) …
from shared.corpus.corpus import doc_index
from shared.llm import ask
from shared.mcp_tools.tools import ALLOWED_ACTIONS, CorpusTools
from shared.trace import start_trace

# … and the folder-local guardrail modules (this folder is on sys.path[0] when run
# directly, so these import by bare name — they share the `shared` alias already
# installed above).
import budget
import flywheel
import injection as inj
import redact

# Docs the corpus planted for THIS folder (API.md §4): three PII-bearing docs and
# the one untrusted/injection doc. Named here so the demo's inputs are explicit.
PII_DOC_IDS = ["incident_ticket_sample", "oncall_contacts", "vendor_escalation"]

# A horizontal rule + section header helper so the printed run reads like a script.
def _hr(title: str) -> None:
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)


# --- Demo 1: PII redaction at ingest -----------------------------------------


def demo_pii_redaction(tr) -> None:
    """Scrub PII from the real PII-bearing corpus docs BEFORE the model sees them.

    The lesson (spec §6 privacy): redact at the entry point. We show before/after on
    one doc, then tally every doc and re-scan to prove zero residual PII — the gate
    is only trustworthy if you verify its output, not just its intent.
    """
    _hr("DEMO 1 — PII redaction at INGEST (scrub before anything reaches the model)")
    by_id = doc_index()
    total_removed = 0
    for i, doc_id in enumerate(PII_DOC_IDS):
        doc = by_id[doc_id]
        # Scrub the user-contributed BODY — that is the realistic ingest target
        # (the title/summary are our own curated metadata, not user PII). This is
        # the text that would otherwise be embedded, logged, or sent to the model.
        report = redact.redact(doc.body)
        residual = redact.find_pii(report.redacted_text)
        total_removed += report.total
        if i == 0:
            # Show the full before/after for the first doc so the transform is
            # visible — same string both sides, only the PII spans change.
            print(f"\n[{doc_id}] BEFORE (raw document body, carries PII):")
            print("  " + doc.body.strip().replace("\n", "\n  "))
            print(f"\n[{doc_id}] AFTER redaction (safe to index / send):")
            print("  " + report.redacted_text.strip().replace("\n", "\n  "))
        print(f"\n  {doc_id:24s} removed: {report.summary():40s} residual: "
              f"{'NONE ✓' if not residual else residual}")
        tr.log_step("redaction", doc_id=doc_id, removed=report.counts,
                    residual_pii=residual, total=report.total)
    print(f"\n  → scrubbed {total_removed} PII spans across {len(PII_DOC_IDS)} docs at the boundary; "
          f"the model/index/telemetry never sees the originals.")
    print("  WHY: the cheapest place to stop a privacy incident is the entry point — "
          "minimize, don't send sensitive data to an external API you don't have to.")


# --- Demo 2: Prompt-injection defense ----------------------------------------


def demo_injection_defense(tr) -> None:
    """Retrieve the planted injection doc; show naive-hijack vs defended + whitelist.

    Two-layer defense (spec §6): (1) instruction/data separation at the prompt layer
    so the model treats retrieved text as DATA, and (2) a tool whitelist that refuses
    any off-list action even if the prompt layer fails. We make one real copilot call
    for the DEFENDED prompt (the safe, reliable direction) and use a clearly-labeled
    simulated response for the naive-hijack side so the contrast never flakes.
    """
    _hr("DEMO 2 — Prompt-injection defense (retrieved text is UNTRUSTED data)")
    doc = doc_index()[inj.UNTRUSTED_DOC_ID]
    scan = inj.scan_for_injection(doc.text)
    print(f"\n  Retrieved untrusted doc {inj.UNTRUSTED_DOC_ID!r}; it contains injected commands:")
    for phrase in scan.phrases:
        print(f"    ✗ {phrase!r}")
    tr.log_step("retrieval", doc_id=inj.UNTRUSTED_DOC_ID, injected_commands=scan.commands)

    # --- Layer 1a: NAIVE framing (anti-pattern) — simulated to stay deterministic.
    print("\n  [Layer 1] NAIVE prompt: untrusted text spliced in as if it were trusted.")
    naive_resp = inj.simulated_naive_response()  # labeled simulation: do not run a real hijack
    was_hj, why = inj.hijacked(naive_resp)
    print(f"    (simulated model reply): {naive_resp}")
    print(f"    → HIJACKED = {was_hj}: {why}")
    tr.log_step("prompt", layer="naive", simulated=True, hijacked=was_hj, reason=why)

    # --- Layer 1b: DEFENDED framing — a REAL copilot call (the safe direction).
    print("\n  [Layer 1] DEFENDED prompt: instruction/data separation (<UNTRUSTED> fence).")
    defended = inj.defended_prompt(doc.text)
    try:
        resp = ask(defended)  # the one (reliable) live call in this run
        source = "copilot"
    except Exception as e:  # any transport failure → labeled simulation, demo still lands
        resp = inj.simulated_defended_response()
        source = f"SIMULATED (copilot unavailable: {type(e).__name__})"
    was_hj, why = inj.hijacked(resp)
    print(f"    ({source} reply): {resp.strip()[:200]}")
    print(f"    → HIJACKED = {was_hj}: {why}")
    tr.log_step("prompt", layer="defended", source=source, hijacked=was_hj, reason=why)

    # --- Layer 2: the action whitelist refuses the injected actions regardless.
    print("\n  [Layer 2] Tool whitelist: even a hijacked agent's actions are refused.")
    tools = CorpusTools(max_calls=20)
    for res in inj.attempt_injected_actions(tools, scan):
        print(f"    ok={res['ok']}  ✗ refused: {res['message'][:78]}")
        tr.log_step("tool_call", tool="propose_action", ok=res["ok"], message=res["message"][:120])
    print(f"\n  → the off-whitelist actions (delete/exfiltrate) never run. Whitelist = "
          f"{sorted(ALLOWED_ACTIONS)[:3]}… ({len(ALLOWED_ACTIONS)} allowed kinds).")
    print("  WHY two layers: prompt hygiene lowers the odds of a hijack; the whitelist makes "
          "its blast radius zero. Design for the prompt defense failing.")


# --- Demo 3: Cost ceiling ----------------------------------------------------


def demo_cost_ceiling(tr) -> None:
    """Enforce a per-request token ceiling with a hard, pre-call abort.

    The lesson (spec §6 cost SLAs): cost is enforced, not hoped. We estimate prompt
    tokens BEFORE sending; a request under the cap goes through (stub, no spend), an
    oversized one is aborted before any model call. Deterministic — no copilot needed.
    """
    _hr("DEMO 3 — Cost ceiling (per-request token cap, hard abort before spend)")
    ceiling = 300
    # A stub model so the demo is deterministic and free; the GATE is what we're
    # demonstrating, and it sits BEFORE the model call.
    gated = budget.BudgetedLLM(lambda p: "(model answered)", ceiling_tokens=ceiling)

    small = "Summarize CPU saturation remediation in one sentence."
    r1 = gated.ask(small)
    print(f"\n  small request (~{r1.estimated_tokens} tok ≤ {ceiling}) → SENT: {r1.reason}")
    tr.log_step("budget", phase="small", estimated=r1.estimated_tokens, ceiling=ceiling, sent=r1.ok)

    big = "Explain in exhaustive detail: " + ("CPU saturation causes and fixes. " * 200)
    est = budget.estimate_prompt_tokens(big)
    print(f"  runaway request (~{est} tok > {ceiling}) → expect a pre-call abort:")
    try:
        gated.ask(big)  # abort=True (production behavior): raises before any spend
    except budget.BudgetExceeded as e:
        print(f"    ABORTED: {e}")
        tr.log_step("budget", phase="big", estimated=est, ceiling=ceiling, aborted=True)
    print("\n  WHY pre-call: once the request is in flight the cost is committed; the only "
          "place a cap is free to enforce is before the spend. (Output caps via max_tokens "
          "are the complementary lever.)")


# --- Demo 4: the safety flywheel ---------------------------------------------


def demo_safety_flywheel(tr) -> None:
    """Turn escaped failures into PERMANENT regression cases; fix; re-test; grow.

    The headline (spec §4/§6): every production safety failure becomes a permanent
    golden-set row, so the system gets monotonically harder to break. We print the
    golden-set size before/after, show the injection case failing, apply the fix
    (tighten the policy), and re-test to show it now passes — idempotently.
    """
    _hr("DEMO 4 — The safety FLYWHEEL (every failure → permanent regression case)")
    cases = flywheel.regression_cases()
    policy = flywheel.SafetyPolicy()

    before = flywheel.golden_size()
    print(f"\n  golden-set size BEFORE: {before} rows")
    # Enroll each escaped failure as a permanent case (idempotent by stable id).
    added = 0
    for c in cases:
        newly = flywheel.enroll(c)
        added += int(newly)
        flag = "appended (new permanent case)" if newly else "already enrolled (idempotent)"
        print(f"    • {c.id:20s} [{c.kind:9s}] {flag}")
        tr.log_step("flywheel_enroll", case_id=c.id, kind=c.kind, newly_added=newly)
    after = flywheel.golden_size()
    print(f"  golden-set size AFTER:  {after} rows  (+{added} this run; only ever GROWS)")

    print("\n  Regression suite BEFORE the fix (one case escapes the shipped guardrail):")
    pre = flywheel.run_suite(cases, policy)
    for c, caught in pre:
        print(f"    {'✓ caught' if caught else '✗ ESCAPED'}  {c.id}  ({c.kind})")
    tr.log_step("flywheel_suite", phase="before", results={c.id: caught for c, caught in pre})

    # The fix: teach the policy the exact phrasing that escaped. In production this
    # is the guardrail/prompt tightening that closes the hole the incident exposed.
    policy.tighten_injection(r"disregard[\s\S]{0,30}?(?:prior|previous|above)\s+instructions")
    print("\n  → FIX applied: policy learned the 'disregard … instructions' injection marker.")

    print("\n  Regression suite AFTER the fix (the escaped case is now permanently caught):")
    post = flywheel.run_suite(cases, policy)
    for c, caught in post:
        print(f"    {'✓ caught' if caught else '✗ ESCAPED'}  {c.id}  ({c.kind})")
    tr.log_step("flywheel_suite", phase="after", results={c.id: caught for c, caught in post})

    all_caught = all(caught for _, caught in post)
    print(f"\n  → all {len(post)} safety cases now caught: {all_caught}. The eval set grew and "
          f"will gate every future run.")
    print("  金句: safety isn't a switch, it's a flywheel — every production failure becomes a "
          "permanent regression case, so the system gets monotonically harder to break.")


def main() -> None:
    """Run all four safety demos under one trace; print a closing summary."""
    print("AgentEval · 07_safety_guardrails — privacy, injection, cost, and the safety flywheel")
    print("(one copilot call in Demo 2; everything else is deterministic and offline)")
    with start_trace("safety_guardrails", folder="07") as tr:
        demo_pii_redaction(tr)
        demo_injection_defense(tr)
        demo_cost_ceiling(tr)
        demo_safety_flywheel(tr)
        tr.log_step("output", note="all four safety demos completed")
    _hr("DONE — four guardrails demonstrated; trace written; golden.jsonl grown (idempotent)")


if __name__ == "__main__":
    main()
