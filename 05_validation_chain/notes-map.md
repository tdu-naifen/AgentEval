# Notes map — 05_validation_chain

How this folder maps to the interview prep notes (板块五).

| Demo element | Interview note | What to say |
|---|---|---|
| The ladder schema→lint→replay→judge→human | **§2 Validate** stage; **§5.2** "没有唯一正确答案怎么评" hierarchy | "validate 给信任" — separate the cheap verifiable checks from the model-based judgment. |
| Replay / dry-run vs known-good & known-bad series | **§1 Validation** ("改配置先跑 lint + dry-run 再 apply"); **§6.2** eval-as-CI-gate | Executable outputs get a real ground truth: run lint/tests/dry-run before apply. |
| Errors fed back → retry → repair | **§2** validate "失败就重试 / 降级 / 转人工" | The retry/degrade/handoff control flow IS the validation loop, not a single check. |
| Degrade to safe default + human handoff | **§1 LLM-as-Actor** ("高风险动作转人工"); **§9** human-in-the-loop | Fail closed: high-risk residue goes to a person, automation never auto-applies a guess. |
| Judge runs LAST, after verifiable rungs | **§5.3** LLM-as-judge failure modes | A biased judge can't be the only gate; verifiable checks gate first. |
| "dry-run before apply" spine | **§6.4** safety checklist; Datadog config-change safety | Tie to validating a monitor/config change before prod, with rollback behind it. |

**Eight-themes coverage (§1):** primarily **Validation**, with **LLM-as-Actor** (the apply gate)
and **Safety & Operations** (fail-closed, human handoff).

**One-line for the panel:** *"Each rung is cheaper than the failure it prevents; verifiable checks
gate before the model judge; and when nothing validates, I fail closed to a safe default plus a
human — never open to a plausible guess."*
