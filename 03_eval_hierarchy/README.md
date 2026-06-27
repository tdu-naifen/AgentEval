# 03 · Evaluation Hierarchy — offline/online + LLM-as-judge with its failure modes

> **The interview script for:** *"How do you evaluate an LLM system when there's
> no single ground-truth answer?"* Run it, then talk through it.

```bash
uv run python 03_eval_hierarchy/run.py      # ~30s; 4 levels + offline/online + κ
```

The demo loads the shared corpus + `golden.jsonl`, climbs all four levels of the
evaluation pyramid, runs the golden set as a CI gate (offline) and a drift monitor
(online), and prints the judge-vs-human **Cohen's κ** at the end. Levels 1–2 and
both offline/online are pure metric code (no LLM); only the judge (L3–L4) calls
copilot (~12 economical one-shot calls).

---

## The framework: the evaluation pyramid

Climb it **only as far as the task forces you**. Each level is more expensive and
more subjective than the one below — so you push evaluation as far *down* the
pyramid as the problem allows, and only spend the level above when the one below
goes blind.

| Level | What | Cost | Objectivity | Blind spot it has |
|---|---|---|---|---|
| **1. Reference-based** | exact-match / ROUGE token overlap vs a reference answer | ~free | objective | **paraphrase** — rewards word reuse, not meaning |
| **2. Task-verifiable** | retrieval (recall@k/MRR/nDCG) + generation (faithfulness/relevance) + **executable** (parse/lint) | cheap | objective | needs ground-truth docs / a runnable output |
| **3. LLM-as-judge** | rubric scoring by a model | $ per call | **biased** | position / verbosity / self-preference / drift |
| **4. Human eval** | hand labels — the calibration gold standard | expensive, slow | the reference | doesn't scale; *use it to calibrate L3* |

**金句 (the one-liner to land):**
> *"LLM-as-judge lets eval scale, but it's a biased model itself — I calibrate it
> against a small human-labeled set and report **κ**, and I pin the judge version."*

---

## Level by level (what the demo proves)

**L1 — Reference-based.** A *correct paraphrase* of the reference answer scores
ROUGE-1 F1 ≈ 0.41 (vs 1.00 for a verbatim copy) and fails exact-match outright.
Cheap and objective, but it grades surface form — the blind spot that forces you
up the pyramid.

**L2 — Task-verifiable, split in two.** RAG eval is **two independent questions**:
- *Retrieval* — did we fetch the right facts? `recall@k` (a missed doc is
  unrecoverable downstream, so it bounds the best possible answer), `MRR` (is a
  relevant doc first?), `nDCG@k` (are *all* relevant docs ranked high?). The demo
  prints a light/dense/hybrid bake-off: hybrid recall@5 ≈ **0.978**.
- *Generation* — `faithfulness` (are the answer's tokens grounded in the retrieved
  context?) and `answer_relevance` (does it address the question?). These are
  **orthogonal**: the demo shows a hallucinated answer that is on-topic
  (relevance 1.0) yet ungrounded (faithfulness ≈ 0.19), and an off-topic dodge that
  fails both.
- *Executable output* — the strongest, cheapest tier: when the model emits a
  config/SQL/code, you **parse it**, you don't ask a judge. The demo lints a good
  vs a malformed Datadog-agent YAML.

> Splitting retrieval from generation is the point: a retriever can "succeed"
> (return a doc) while handing generation semantically wrong context — metrics look
> fine, the answer breaks. Measure them separately to localize the failure.

**L3 — LLM-as-judge + its four failure modes, each with a mitigation:**

| Failure mode | What goes wrong | Mitigation (in the demo) |
|---|---|---|
| **Position bias** | judge favors answer by *slot* (A vs B), not content | run pairwise in **both orders**, reconcile; a flip ⇒ return "tie" |
| **Verbosity bias** | longer answer scores higher regardless of quality | rubric constraint "ignore length"; show a long-but-empty answer lose (5 vs 1) |
| **Self-preference** | judge over-scores its own model family's style | judge with a **different** model; anchor on a rubric; calibrate (L4) |
| **Judge drift** | the instrument changes silently under you | **pin + stamp** the judge version (`rubric-judge-v1`); gate refuses cross-version compares |

**L4 — Human eval calibrates the judge.** We binarize the judge's 1–5 score and
compare to a small committed hand-labeled set (`human_labels.json`, 10 rows, a few
deliberately adversarial) with **Cohen's κ**. The demo prints **κ ≈ 0.80**
("substantial", Landis-Koch). κ — not raw % agreement — because if most answers
are "good", two labelers who always say "good" agree 90% while sharing *zero*
signal; κ subtracts that chance agreement.

> **An uncalibrated judge is just another unevaluated model.** κ is its receipt.

---

## Offline vs online (§5.1)

- **Offline** = run `golden.jsonl` as a **CI regression gate**. Compare measured
  `recall@k` to a reviewed `baseline.json`; **PASS/FAIL** and *block the merge* if
  it regressed beyond tolerance. Deterministic, no live traffic, runs on every PR.
  The demo also shows the gate has teeth (a −0.10 candidate would block).
- **Online** = sample a **live traffic stream + feedback** you can't label in
  advance. The demo runs two windows; in the second, traffic drifts off-domain,
  retrieval **confidence collapses** (max-cosine 0.80 → ~0.45) and synthetic
  thumbs-down spikes, **raising a drift alarm**. Offline eval structurally cannot
  see this — it only knows the queries you anticipated.

> Offline catches *regressions* before ship; online catches *drift* after. The
> drift you find online becomes a new golden row — the eval flywheel (folder 07).

---

## Why not the alternative?

- **"Just use one number / one LLM judge score."** A judge is a biased model; an
  unpinned, uncalibrated judge gives you a confident number you can't trust. Report
  κ and pin the version, or you're measuring with an uncalibrated instrument.
- **"Just use ROUGE/BLEU."** Reference metrics are paraphrase-blind (L1 proves it).
  Fine for extractive tasks, wrong for open-ended answers.
- **"Just run the golden set (offline only)."** Offline can't see distribution
  drift — new intents, off-domain traffic. You need the online signal too.
- **"Skip retrieval metrics, judge the final answer."** Then you can't tell a
  retrieval miss from a generation miss; you lose the ability to fix the right
  stage.

---

## Ties to **Datadog LLM Observability**

This folder is the eval half of an LLM-observability product:
- **Offline regression gate** ↔ evaluating prompt/model changes against a dataset
  before they ship (Datadog's experiments/evaluations on datasets).
- **LLM-as-judge with bias controls + κ** ↔ managed evaluators that must be
  trustworthy, hence pinned and human-calibrated.
- **Online drift monitor on confidence + feedback** ↔ production monitors on
  quality/feedback signals that fire when live traffic stops matching what you
  tested — the trace + evaluation loop Datadog sells as one surface.
- **The flywheel** ↔ a flagged production failure becomes a permanent golden/eval
  case (folder 07), so the eval set only grows.

---

## Files

| File | Role |
|---|---|
| `run.py` | the narrated walkthrough — all 4 levels + offline/online + κ; writes a trace |
| `metrics.py` | LLM-free core: ROUGE/exact (L1), recall@k/MRR/nDCG + faithfulness/relevance + YAML lint (L2), Cohen's κ (L4) |
| `judge.py` | LLM-as-judge (L3): rubric scoring + position-debiased pairwise; pinned `JUDGE_VERSION` |
| `human_labels.json` | committed hand-labeled calibration set (10 rows, some adversarial) |
| `baseline.json` | stored baseline for the offline regression gate |
| `notes-map.md` | map to interview notes §5.1 / §5.2 / §5.3 |
