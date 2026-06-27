# 06 · Pipeline vs Agent — same task, two architectures, measured

> **Interview script.** This folder turns the highest-frequency LLM-systems-design
> question — *"would you build a pipeline or an agent?"* — into an empirical,
> data-backed answer. Run it, then read it aloud.

```bash
uv run python 06_pipeline_vs_agent/run.py      # ~80s, ~12 copilot calls
```

---

## §4 — The architecture choice (definitions)

Both terms describe **who owns the control flow** — the sequence of steps that turn
a question into an answer.

| | **Pipeline** | **Agent** |
|---|---|---|
| Control flow | **Fixed in code.** The engineer decided the steps at design time. | **Decided by the model**, one step at a time, from what it has seen so far. |
| The model's job | Supply *judgment* at known points (e.g. synthesize an answer). | Supply *judgment **and** control* (which tool next, when to stop). |
| Steps here | `retrieve → synthesize → validate` (always, in that order). | `search → inspect → read → … → mark_done` (the model re-plans each turn). |
| LLM calls | **Constant** (1). | **Variable** (data-dependent; 4 in this run). |
| Failure mode | Brittle if the fixed path is wrong (no adaptivity). | Unpredictable: cost, latency, and answer can drift run to run. |

The same task is solved twice over the **same corpus and the same prebuilt index**;
only the control flow changes — so the measurement is about architecture, nothing else.

**The task** (golden row `g002`): *"error E1342 on shard restart"* → produce a cited
root cause + fix. A closed, gradeable SRE question both architectures can solve.

---

## The measured trade-off (this run)

| metric | pipeline | agent | reading |
|---|---|---|---|
| latency / run | **5.5 s** | 19.8 s | agent ~3.6× slower |
| LLM calls | **1 (1..1)** | 4 (4..4) | agent ~4× the copilot requests = ~4× the $ |
| tokens (approx) | **695** | 1584 | one synthesis prompt vs a growing transcript |
| distinct answers / 3 runs | 1 | 1 | predictability (lower = better) |
| quality vs golden | 1.0 | 1.0 | **identical** — the task never needed exploration |

*Numbers vary slightly per run (copilot latency jitter); the **ratios** are the
lesson and they reproduce.* The harness runs each variant **N=3×** precisely so
predictability is measurable at all — a single run cannot show variance.

### Why the quality tie is the punchline, not a disappointment

The agent spent ~4× the calls and ~3.6× the latency to reach **the same answer**.
For a task whose steps are known in advance (you always retrieve, then synthesize),
the agent's autonomy is capability you **pay for and never cash in**. That is the
whole argument for defaulting to a pipeline — made of numbers, not opinion.

> The agent's variable call count is the cost that *bites at scale*: even when N=3
> happened to converge, the agent **can** loop, re-search, or exhaust its step
> budget — the harness reports `calls (min..max)` and `distinct answers` exactly so
> that variance is visible the moment it appears.

---

## 金句

> **"An agent buys flexibility by spending predictability, cost, and evaluability —
> so I default to a pipeline and pay for an agent only on the steps that genuinely
> need open-ended exploration."**

A pipeline is *evaluable* because every run is identical: you can pin a regression
test to it. An agent's run-to-run variance is the same property that makes it harder
to test, budget, and trust — predictability and evaluability are the same coin.

---

## Why not the alternative?

- **"Why not always an agent? It's more capable."** Capability you don't use is pure
  cost. Here the agent is 4× the calls for 0× the quality gain. Worse, its variable
  call count and (potentially) variable answer make cost forecasting and regression
  testing harder. Reach for it only when the next step truly isn't known in advance.
- **"Why not always a pipeline? It's cheaper."** A pipeline's fixed control flow is a
  liability when the task *needs* to branch on what it finds — multi-hop research,
  open-ended triage, "keep digging until you can explain the anomaly." Forcing those
  into fixed steps either under-fetches (wrong answer) or over-fetches every step
  (the cost you were avoiding). That branch point is exactly where the agent earns
  its keep — and where folders 02 and 04 deliberately use one.
- **Why measure at all?** Because "pipeline vs agent" is otherwise an argument from
  taste. The table makes the default (pipeline) and the upgrade trigger (the task
  needs dynamic next-step decisions) a claim you can defend with data.

---

## Tie to Datadog (§7 — cost / latency / reliability at scale)

- **Fixed enrichment pipeline** — parse an alert → retrieve related runbooks →
  summarize → tag. This fires on **millions of telemetry events**; it must have
  predictable per-event cost and latency and be regression-testable. **Keep it a
  pipeline.** A 4× call multiplier here is a 4× bill and a 4× latency budget across
  the whole stream.
- **Autonomous investigation agent** — the rare, genuinely open-ended incident where
  the next step depends on what the last step found ("p99 spiked, CPU/mem fine →
  check the network → check the upstream → …"). Here adaptivity is the value, the
  per-incident cost is amortized over few incidents, and a human is in the loop.
  **This is where you pay for an agent.**
- The engineering discipline is **routing**: default everything to the cheap,
  predictable pipeline, and gate the expensive autonomous path behind "is this step
  actually open-ended?" — the same decision this folder measures on one task.

---

## What's in the folder

| file | role |
|---|---|
| `common.py` | the shared task (golden `g002`), the prebuilt hybrid index, the `LLMMeter` cost probe, the deterministic golden grader |
| `pipeline.py` | fixed `retrieve → synthesize → validate` (1 LLM call; code owns control) |
| `agent.py` | observed `ask_json` loop over `CorpusTools` (model owns control; variable calls) |
| `measure.py` | run each variant N× and aggregate latency / cost / predictability / quality |
| `run.py` | orchestrate, print the table + data-backed conclusion; write traces for both |

### A note on the agent path (honest labeling)

The agent uses the **observed `ask_json` loop over `CorpusTools`** — `API.md` §3.2 /
spec §6's documented, guaranteed fallback for driving the tools. `API.md` flags live
copilot↔MCP agent-driving as the flaky-but-primary path; the fallback drives the
**same tool layer** from Python while the **model picks every action and decides when
to stop**. The autonomy that the measurement is about — variable control flow, a
model-owned stop condition — is genuine, and the harness/comparison always runs. Each
agent run's trace (`00_shared/traces/06_agent-*.jsonl`) shows the real
`search → get_doc_summary → get_doc → mark_done` loop with the model's thoughts.
