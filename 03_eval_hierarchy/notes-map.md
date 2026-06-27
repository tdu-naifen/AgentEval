# notes-map · 03_eval_hierarchy → interview §5

Maps each artifact in this folder to the interview-note sections it covers, so you
can revise from the code and the code from the notes. (Spec §4: every folder ships
a `notes-map.md` linking to the interview-note section numbers it covers.)

## §5.1 — Offline vs online evaluation

| Note point | Where it lives | What to say |
|---|---|---|
| Offline = regression gate on a fixed set, pre-ship | `run.py::offline_regression_gate`, `baseline.json` | "Run the golden set in CI; compare recall@k to a reviewed baseline; **block the merge** on regression. Deterministic, no live traffic." |
| Offline gate must have teeth | `run.py::offline_regression_gate` (the −0.10 sanity candidate) | "It's not a rubber stamp — a regressed candidate fails." |
| Online = sample live traffic + feedback you can't pre-label | `run.py::online_drift_monitor` | "You have no labels online, so you lean on label-free signals: retrieval confidence + user feedback." |
| Online catches distribution drift offline can't | `run.py::online_drift_monitor` (window A vs B, conf 0.80→0.45) | "Offline only knows the queries you anticipated; online catches new/off-domain intents." |
| The flywheel: drift → new golden case | README "Offline vs online" + ties to folder 07 | "What I catch online becomes a permanent regression row." |

## §5.2 — The evaluation hierarchy (the pyramid)

| Note point | Where it lives | What to say |
|---|---|---|
| L1 reference-based: exact / ROUGE; cheap, objective, paraphrase-blind | `metrics.py::exact_match/rouge1/rouge_l`, `run.py::level1_reference` | "Free and objective, but it grades word reuse — a correct paraphrase scores ~0.4 vs 1.0 for a copy." |
| L2 retrieval metrics: recall@k / MRR / nDCG vs `relevant_doc_ids` | `metrics.py::recall_at_k/mrr/ndcg_at_k/evaluate_retrieval`, `run.py::level2` 2a | "recall bounds the best possible answer; MRR rewards rank-1; nDCG rewards ranking *all* relevant high." |
| L2 generation metrics: faithfulness + answer-relevance (orthogonal) | `metrics.py::faithfulness/answer_relevance`, `run.py::level2` 2b | "Faithfulness = grounded in context (catches hallucination); relevance = addresses the question (catches a dodge). Different failures." |
| L2 executable output = strongest, cheapest ground truth | `metrics.py::check_yaml_config`, `run.py::level2` 2c | "If the output runs (config/SQL/code), parse it — don't ask a judge." |
| Split retrieval vs generation eval | `run.py::level2` (both halves) + README | "A retriever can succeed while generation fails on bad context; separate them to localize the bug." |
| L3 LLM-as-judge: rubric scoring | `judge.py::judge_answer`, `run.py::level3` | "Scales eval past human labeling when there's no reference string." |
| L4 human eval = calibration gold standard | `human_labels.json`, `run.py::level4_human_calibration` | "Small, expensive, the reference — its job here is to calibrate the judge." |

## §5.3 — LLM-as-judge failure modes + κ calibration

| Note point | Where it lives | What to say |
|---|---|---|
| Position bias → pairwise both orders, average | `judge.py::judge_pairwise_debiased`, `run.py::level3` mode 2 | "Judges favor a slot, not content. Run A-vs-B *and* B-vs-A; a flip ⇒ tie." |
| Verbosity bias → rubric constraint + demo | `judge.py::_RUBRIC_PREAMBLE`, `run.py::level3` mode 1 (h06 vs h10) | "Judges over-reward length. Rubric says 'ignore length'; a long-but-empty answer loses 1 vs 5." |
| Self-preference → different judge model + anchor + calibrate | `run.py::level3` mode 3 | "A model favors its own style; judge with a different family, anchor on a rubric, and let κ expose residual bias." |
| Judge drift → pin + stamp the judge version | `judge.py::JUDGE_VERSION`, `baseline.json::judge_version`, `run.py::level3` mode 4 | "Two scores compare only if the judge is identical; pin and stamp the version, refuse cross-version compares." |
| Cohen's κ (chance-corrected agreement), not raw % | `metrics.py::cohen_kappa`, `run.py::level4_human_calibration` | "Raw % agreement lies when one label dominates; κ subtracts chance. Demo prints κ ≈ 0.80 = substantial." |
| "Uncalibrated judge = unevaluated model" | `run.py::level4` verdict + README 金句 | The headline line for this folder. |

## The folder's 金句

> "LLM-as-judge lets eval scale, but it's a biased model itself — I calibrate it
> against a small human-labeled set and report κ, and I pin the judge version."
