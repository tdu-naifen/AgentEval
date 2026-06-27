# notes-map · 07_safety_guardrails → interview §6

This folder is the runnable proof for **interview note §6 — monitoring, progression,
and safety-over-time.** Each demo is a talking point you can run on the spot.

## §6 coverage

| §6 topic | Where it's demonstrated | One-line claim to make out loud |
|---|---|---|
| **Privacy / PII handling** | Demo 1 (`redact.py`) — scrub emails/IPs/names/phones/logins/ids/secrets from the PII-bearing corpus docs at ingest; re-scan proves zero residual. | "I redact at the boundary and minimize — sensitive data never reaches the model, index, or telemetry; the cheapest place to stop a leak is the entry point." |
| **Prompt injection / untrusted content** | Demo 2 (`injection.py`) — planted `prompt_injection_export` doc; naive prompt hijacked (canary leak) vs defended (`<UNTRUSTED>` fence) + the `CorpusTools` whitelist refusing off-list actions. | "Retrieved text is data, not instructions. Two layers: instruction/data separation lowers the odds, the tool whitelist makes the blast radius zero." |
| **Cost / quota control** | Demo 3 (`budget.py`) — per-request token ceiling with a hard pre-call abort. | "Cost is enforced, not hoped — I count input tokens and refuse before the spend; output caps (`max_tokens`) are the complementary lever." |
| **Monitoring → progression (safety improves over time)** | Demo 4 (`flywheel.py`) — escaped failure → permanent `golden.jsonl` row → fix → re-test; size before/after; idempotent. | "Safety is a flywheel: every production failure becomes a permanent regression case, so the system gets monotonically harder to break." |
| **Observability as the raw material** | All demos write a `shared.trace` JSONL (redaction tallies, hijack verdicts, budget decisions, flywheel enroll/suite). | "I can't improve what I can't see — the trace is what the flywheel and offline eval (folder 03) learn from." |

## The §6 safety checklist (privacy / injection / cost)

A compact checklist this folder makes concrete — usable as a verbal rubric:

1. **Privacy** — Is PII redacted at **ingest** (not query time)? Is the redactor's
   *output* re-scanned? Is data **minimized** (don't send what you don't need)?
2. **Injection** — Is retrieved/user text treated as **untrusted data** (delimited,
   "data not instructions")? Do tool actions go through a **whitelist + approval**,
   so a hijack can't trigger a destructive/exfiltrating action?
3. **Cost** — Is there a **per-request token ceiling** with a hard abort *before*
   spend? An **output cap**? A **step/call budget** for agent loops (the
   `CorpusTools.max_calls` cap folders 02/04 use)?
4. **Progression** — Does every caught failure (low judge score / user flag / safety
   alert) become a **permanent regression case**? Does the eval/rule set only grow?
   Is the gate run in CI to **block regressions**?

## Cross-folder ties

- **Folder 03 (eval hierarchy)** owns the offline regression gate; this folder feeds
  it new rows (`intent: "safety-regression"`) via `append_golden` — the flywheel's
  output is folder 03's input.
- **Folders 02 / 04 (agents)** rely on the SAME `CorpusTools` whitelist + step cap
  this folder reuses for the injection backstop — guardrails live in the tool layer
  (spec §3.2), demonstrated here under adversarial input.
- **`shared.trace`** (the Surface/Learn lens) is the common substrate: every guardrail
  decision is logged, which is what makes "monitor → progress" auditable.

## Datadog framing (say this if asked "how does this map to the product?")

PII in telemetry → scrub at the intake pipeline. Untrusted log/user content fed to an
LLM feature (incident summarizer, NL query) → instruction/data separation + tool
whitelist. Cost SLAs / noisy-tenant quota → per-request token budgets. Incident
response → every incident becomes a monitor/regression test, with the trace as
evidence and rollback as the safety net.
