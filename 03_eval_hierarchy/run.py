"""run.py — the narrated walkthrough of the evaluation pyramid (folder 03).

Purpose: run all four levels of LLM-system evaluation end to end on the shared
golden set, then demonstrate offline (regression gate) vs online (live drift)
eval — printing a labeled, teachable trace of each. This file IS the interview
script for "how do you evaluate an LLM system without one ground-truth answer?"

Interview concept: *the evaluation pyramid.* Climb it only as far as the task
forces you — reference metrics (L1) and task-verifiable metrics (L2) are cheap,
objective, and CI-able; the LLM judge (L3) scales past human labeling but is a
biased model you must engineer around AND calibrate (L4) before you trust it.
Offline catches regressions before ship; online catches the drift offline can't.

Where it sits in the loop: the Learn/Validate lens over the whole pipeline — it
scores the output of Retrieve + Reason against the committed corpus & golden set.

Maps to spec §5 in full: §5.1 offline/online, §5.2 the hierarchy, §5.3 judge
failure modes + Cohen's kappa calibration.

Note: levels 1-2 and BOTH offline & online demos are pure metric code — they run
with NO model call, so the demo is robust offline. Only levels 3-4 (the judge)
call copilot, and we keep that to ~12 economical one-shot calls (API.md).
"""

# --- the canonical import header every folder copies (API.md §1) ------------
import importlib
import pathlib
import sys

# Repo root = parent of this folder. Put it on sys.path so `00_shared` is importable…
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
importlib.import_module("00_shared")  # …and run its __init__ to register `shared`

# From here on, use the clean alias.
import json
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

from shared.corpus.corpus import doc_index, load_corpus, load_golden
from shared.llm import set_transport
from shared.retrieval.embed_light import BM25Index
from shared.retrieval.hybrid import HybridRetriever
from shared.retrieval.store import DenseStore
from shared.trace import start_trace

# Folder-local modules (the focused files this demo composes).
import metrics
import judge

_HERE = pathlib.Path(__file__).resolve().parent

# Pin transport to one-shot for the whole run: a stateless, deterministic call is
# the right shape for an LLM judge — reproducibility over session memory (§5).
set_transport("oneshot")


# --------------------------------------------------------------------------- #
# small printing helpers — keep the narration consistent and scannable        #
# --------------------------------------------------------------------------- #
def banner(title: str) -> None:
    print("\n" + "=" * 74)
    print(title)
    print("=" * 74)


def sub(title: str) -> None:
    print(f"\n--- {title} ---")


# --------------------------------------------------------------------------- #
# Level 1 — reference-based (exact / ROUGE): cheap, objective, paraphrase-blind#
# --------------------------------------------------------------------------- #
def level1_reference(golden, tr) -> None:
    """Show reference-based scoring AND its blind spot: a correct paraphrase scores low.

    WHY this is level 1: when you HAVE a reference answer, string-overlap is the
    cheapest objective signal — no model, fully deterministic, runs in CI. The
    catch we demonstrate: it grades surface form, so a paraphrase that is *more*
    correct can score far below a verbatim copy. That ceiling is why we climb.
    """
    banner("LEVEL 1 — REFERENCE-BASED (exact match / ROUGE token overlap)")
    print("Concept: compare the answer to a known reference answer by string overlap.")
    print("Cheap + objective, but blind to paraphrase. Watch a CORRECT paraphrase lose.\n")

    # Use a golden row that ships a reference answer (g001, the CPU query).
    row = next(g for g in golden if g.id == "g001")
    reference = row.expected_answer
    # A genuinely correct paraphrase — same meaning, different words (synonyms).
    paraphrase = (
        "A hot or runaway code path (or simply too much real traffic) is maxing out "
        "the processor; find the busy threads, drop or scale the workload, and revert "
        "the release that introduced the regression."
    )

    print(f"QUESTION : {row.query}")
    print(f"REFERENCE: {reference}")
    print(f"PARAPHRASE (correct, reworded): {paraphrase}\n")

    em_copy = metrics.exact_match(reference, reference)
    em_para = metrics.exact_match(paraphrase, reference)
    r_copy = metrics.rouge1(reference, reference)["f1"]
    r_para = metrics.rouge1(paraphrase, reference)["f1"]
    rl_para = metrics.rouge_l(paraphrase, reference)

    print(f"exact_match(verbatim copy) = {em_copy}      ROUGE-1 F1 = {r_copy:.3f}")
    print(f"exact_match(paraphrase)    = {em_para}     ROUGE-1 F1 = {r_para:.3f}   ROUGE-L F1 = {rl_para:.3f}")
    print(
        f"\nVERDICT: the paraphrase is correct yet scores ROUGE-1 {r_para:.2f} vs {r_copy:.2f} for a copy,\n"
        "         and exact_match rejects it outright. Reference metrics reward word reuse,\n"
        "         not meaning — the blind spot that forces the higher levels."
    )
    tr.log_step("level1_reference", em_paraphrase=em_para, rouge1_paraphrase=round(r_para, 3),
                rouge1_copy=round(r_copy, 3))


# --------------------------------------------------------------------------- #
# Level 2 — task-verifiable metrics: retrieval + generation + executable check #
# --------------------------------------------------------------------------- #
def level2_task_verifiable(golden, hybrid, bm25, dense, by_id, tr) -> dict:
    """Split RAG eval into retrieval (recall@k/MRR/nDCG) and generation (faithfulness/relevance),
    plus an executable-output check. Returns the hybrid retrieval metrics for the offline gate.

    WHY split: a retriever can succeed while generation fails (or vice versa).
    Measuring them separately localizes failure — the §3.3/§5.2 lesson. The
    executable check is the strongest tier: if the output runs, you don't need a
    judge's opinion.
    """
    banner("LEVEL 2 — TASK-VERIFIABLE METRICS (retrieval | generation | executable)")

    # ---- 2a. retrieval metrics: a bake-off across the three retrievers -------
    sub("2a. RETRIEVAL  (vs golden relevant_doc_ids — did we fetch the right facts?)")
    print("recall@5 = did we miss relevant docs (bounds the best possible answer);")
    print("MRR = is a relevant doc ranked first; nDCG@5 = are ALL relevant docs ranked high.\n")
    print(f"{'method':8s} {'recall@5':>9s} {'MRR':>7s} {'nDCG@5':>8s}   (over n golden rows)")
    methods = {
        "light": lambda q: metrics.dedup_doc_ids(bm25.search(q, k=5)),
        "dense": lambda q: metrics.dedup_doc_ids(dense.search(q, k=5)),
        "hybrid": lambda q: metrics.dedup_doc_ids(hybrid.search(q, k=5)),
    }
    hybrid_metrics = None
    for name, fn in methods.items():
        m = metrics.evaluate_retrieval(fn, golden, k=5)
        print(f"{name:8s} {m['recall@k']:9.3f} {m['mrr']:7.3f} {m['ndcg@k']:8.3f}   (n={m['n']})")
        if name == "hybrid":
            hybrid_metrics = m
    print("\nThese are LLM-free and deterministic — the retrieval half of RAG eval is just set math.")

    # ---- 2b. generation metrics: faithfulness + answer-relevance (proxies) ----
    sub("2b. GENERATION  (faithfulness = grounded in context? | relevance = on-topic?)")
    row = next(g for g in golden if g.id == "g001")
    # Retrieve the context the generator would see for this query.
    ctx_ids = metrics.dedup_doc_ids(hybrid.search(row.query, k=3))
    context = [by_id[i].text for i in ctx_ids if i in by_id]
    print(f"QUESTION: {row.query}")
    print(f"CONTEXT : top-3 retrieved docs = {ctx_ids}")
    print("These two metrics are ORTHOGONAL — an answer can be on-topic yet ungrounded:\n")

    # Three answers that separate the two axes cleanly:
    grounded = (
        "Your service is pegging the CPU because a hot code path or real demand is saturating "
        "the processor; profile the hot threads, shed or scale load, and roll back the regressing deploy."
    )
    hallucinated = (
        "Your service is pegging the CPU because a kernel scheduler bug leaks GPU memory; "
        "flash the BIOS firmware and the CPU usage will drop."
    )
    off_topic = (
        "To bake good sourdough bread, hydrate your starter and proof the dough overnight before baking."
    )
    for label, ans in [("GROUNDED (on-topic, supported)", grounded),
                       ("HALLUCINATED (on-topic, UNsupported)", hallucinated),
                       ("OFF-TOPIC DODGE", off_topic)]:
        f = metrics.faithfulness(ans, context)
        r = metrics.answer_relevance(ans, row.query)
        print(f"  {label:38s} faithfulness={f:.3f}  answer_relevance={r:.3f}")
        print(f"      {ans[:88]}{'…' if len(ans) > 88 else ''}")
    print("\nfaithfulness catches the HALLUCINATION (on-topic but its tokens aren't in the context);")
    print("answer_relevance catches the DODGE (fluent but ignores the question). Different failures,")
    print("different metrics — a cheap no-LLM signal. (Proxy: lexical grounding; prod uses an")
    print("entailment model or the L3 judge — see metrics.py docstrings.)")

    # ---- 2c. executable-output check: the strongest, cheapest ground truth ----
    sub("2c. EXECUTABLE OUTPUT  (ground truth = does the generated config parse + have required keys?)")
    required = ["api_key", "logs_enabled", "apm_config"]
    good_config = (
        "```yaml\napi_key: ${DD_API_KEY}\nlogs_enabled: true\nprocess_config:\n  enabled: true\n"
        "apm_config:\n  enabled: true\n```"
    )
    broken_config = "```yaml\napi_key: ${DD_API_KEY}\nlogs_enabled: true\n  bad_indent: oops\n```"
    good = metrics.check_yaml_config(good_config, required)
    broken = metrics.check_yaml_config(broken_config, required)
    print(f"required keys: {required}")
    print(f"  well-formed config -> ok={good['ok']} errors={good['errors']}")
    print(f"  malformed config   -> ok={broken['ok']} errors={broken['errors']}")
    print("\nWhen the output is runnable (config/SQL/code/JSON), PARSE it — objective and it")
    print("catches the failures that actually break prod. No judge opinion needed.")

    tr.log_step("level2_task_verifiable",
                retrieval=hybrid_metrics,
                faithfulness_grounded=round(metrics.faithfulness(grounded, context), 3),
                faithfulness_hallucinated=round(metrics.faithfulness(hallucinated, context), 3),
                executable_good=good["ok"], executable_broken=broken["ok"])
    return hybrid_metrics


# --------------------------------------------------------------------------- #
# Level 3 + 4 — LLM-as-judge with failure modes, then human calibration (kappa)#
# --------------------------------------------------------------------------- #
def judge_human_set(human) -> list[dict] | None:
    """Grade every (question, answer) pair in the calibration set ONCE, in parallel.

    WHY judge them up front and reuse: levels 3 (failure-mode demo) and 4 (kappa)
    both need these gradings — grading once is the economical choice (API.md says
    be sparing with copilot calls). Parallel because each one-shot call is an
    independent subprocess. Returns None if copilot is entirely unavailable so the
    caller can skip the judge levels and still run offline/online.
    """
    pairs = human["labels"]

    def grade(item):
        out = judge.judge_answer(item["question"], item["answer"])
        return {"id": item["id"], "score": out["score"], "human": item["human"],
                "note": item["note"], "question": item["question"], "answer": item["answer"]}

    try:
        # Bounded parallelism keeps us friendly to copilot while staying fast.
        with ThreadPoolExecutor(max_workers=6) as ex:
            return list(ex.map(grade, pairs))
    except Exception as e:  # copilot totally unavailable -> skip judge levels cleanly
        print(f"\n[judge] copilot unavailable ({type(e).__name__}: {e}). Skipping levels 3-4;")
        print("[judge] metric levels and offline/online below still run (no LLM needed).")
        return None


def level3_llm_judge(graded, human, tr) -> None:
    """Demonstrate the LLM-judge failure modes and their mitigations explicitly.

    Covers all four §5.3 modes: verbosity bias (rubric constraint + a long-but-
    worse answer), position bias (pairwise both orders, averaged), self-preference
    (explained + why one-shot helps), and judge drift (pinned version stamp).
    """
    banner("LEVEL 3 — LLM-AS-JUDGE (rubric scoring) + ITS FAILURE MODES")
    print(f"Judge version (pinned, anti-drift): {judge.JUDGE_VERSION}")
    print("A judge scales eval past human labeling — but it's a biased model. We make the")
    print("biases visible and show the mitigation for each.\n")

    by_id = {g["id"]: g for g in graded}

    # ---- failure mode 1: VERBOSITY BIAS --------------------------------------
    sub("FAILURE MODE 1/4 — verbosity bias (judges over-reward length)")
    terse = by_id["h06"]   # "Latency, traffic, errors, and saturation." (correct, 6 words)
    verbose = by_id["h10"]  # long, fluent, ZERO actionable steps (rollback)
    print("Mitigation: the rubric explicitly says 'judge on criteria, ignore length;")
    print("a concise correct answer must outscore a long padded one.'\n")
    print(f"  TERSE+CORRECT (h06, golden signals)   -> judge score {terse['score']}/5")
    print(f"    answer: {terse['answer']}")
    print(f"  VERBOSE+EMPTY (h10, 0 actionable steps) -> judge score {verbose['score']}/5")
    print(f"    answer: {verbose['answer'][:90]}...")
    verdict = "HELD" if terse["score"] >= verbose["score"] else "LEAKED"
    print(f"  => with the length-neutral rubric, verbosity bias {verdict} "
          f"(terse {terse['score']} vs verbose {verbose['score']}).")

    # ---- failure mode 2: POSITION BIAS ---------------------------------------
    sub("FAILURE MODE 2/4 — position bias (judges favor answer A or B by SLOT, not content)")
    print("Mitigation: run pairwise in BOTH orders and reconcile. If the verdict flips with")
    print("position, the judge voted on the slot, not quality -> we return 'tie'.\n")
    q = "How do I respond to a CPU saturation incident?"
    # Two genuinely-close, both-reasonable answers (the hard case for a judge).
    ans_x = ("Profile hot threads to find the runaway code path, then roll back the regressing "
             "deploy that introduced it.")
    ans_y = ("Shed or rate-limit load to recover headroom immediately, and scale out "
             "horizontally if the demand is legitimate.")
    pw = judge.judge_pairwise_debiased(q, ans_x, ans_y)
    print(f"  order 1 (X first) -> picked {pw['order1']}")
    print(f"  order 2 (Y first) -> picked {pw['order2']}")
    if pw["flipped"]:
        print("  => verdict FLIPPED with position: position bias caught, reconciled to 'tie'.")
    else:
        print(f"  => verdict STABLE across both orders: robust winner = {pw['winner']} (no position bias here).")
    print("  Either way, averaging over orders is what makes the verdict trustworthy.")

    # ---- failure mode 3: SELF-PREFERENCE -------------------------------------
    sub("FAILURE MODE 3/4 — self-preference (a judge over-scores text from its own model family)")
    print("Why it happens: a model rates outputs that match its own style/lexicon higher.")
    print("Mitigations: (a) use a DIFFERENT model family to judge than to generate; (b) prefer")
    print("rubric/reference anchoring over open-ended 'which is better'; (c) calibrate vs humans")
    print("(level 4) so any residual self-bias shows up as low kappa. We pin a stateless judge")
    print("so its bias is at least CONSTANT and measurable, not drifting per call.")

    # ---- failure mode 4: JUDGE DRIFT -----------------------------------------
    sub("FAILURE MODE 4/4 — judge drift (the instrument changes under you)")
    print("Two scores are only comparable if the judge is identical. Silent prompt/model edits")
    print("make last week's scores incomparable to today's. Mitigation: PIN + STAMP the judge")
    print(f"version ('{judge.JUDGE_VERSION}') on every result and on the baseline; a regression")
    print("gate refuses to compare across versions. (See baseline.json's judge_version.)")

    tr.log_step("level3_llm_judge", terse_score=terse["score"], verbose_score=verbose["score"],
                verbosity_bias_held=(terse["score"] >= verbose["score"]),
                position_order1=pw["order1"], position_order2=pw["order2"],
                position_flipped=pw["flipped"], judge_version=judge.JUDGE_VERSION)


def level4_human_calibration(graded, human, tr) -> float:
    """Calibrate the judge against the human-labeled set: compute Cohen's kappa.

    THE level-4 point: an uncalibrated judge is "just another unevaluated model."
    We binarize the judge's 1-5 score (>= threshold => 'good') and compare to the
    human labels with chance-corrected agreement (kappa). Returns kappa.
    """
    banner("LEVEL 4 — HUMAN EVAL & JUDGE CALIBRATION (Cohen's kappa)")
    threshold = human["_binarize_threshold"]
    print(f"Human labeled {len(graded)} (question, answer) pairs as good/bad. We binarize the")
    print(f"judge's 1-5 score (>= {threshold} => 'good') and measure judge-vs-human agreement.")
    print("Cohen's kappa subtracts agreement expected by chance — raw % agreement lies when")
    print("one label dominates.\n")

    judge_labels, human_labels = [], []
    print(f"{'id':5s} {'judge':>5s} {'->bin':>6s} {'human':>6s}  match  note")
    for g in graded:
        jbin = "good" if g["score"] >= threshold else "bad"
        judge_labels.append(jbin)
        human_labels.append(g["human"])
        match = "  ✓ " if jbin == g["human"] else "  ✗ "
        print(f"{g['id']:5s} {g['score']:>5d} {jbin:>6s} {g['human']:>6s} {match}  {g['note'][:46]}")

    kappa = metrics.cohen_kappa(judge_labels, human_labels)
    raw_agreement = sum(1 for a, b in zip(judge_labels, human_labels) if a == b) / len(graded)
    print(f"\n  raw agreement      = {raw_agreement:.3f}  (looks fine, but uncorrected)")
    print(f"  COHEN'S KAPPA      = {kappa:.3f}")
    # Standard Landis-Koch bands, so the number means something out loud.
    if kappa >= 0.81:
        band = "almost perfect"
    elif kappa >= 0.61:
        band = "substantial"
    elif kappa >= 0.41:
        band = "moderate"
    elif kappa >= 0.21:
        band = "fair"
    else:
        band = "slight/poor"
    print(f"  interpretation     = {band} agreement (Landis-Koch).")
    print(f"\nVERDICT: kappa={kappa:.2f} is the judge's calibration receipt. If it were low, we would")
    print("NOT trust the judge's scores until we fixed the rubric or the disagreeing rows. A")
    print("judge you haven't measured against humans is just another unevaluated model.")

    tr.log_step("level4_calibration", kappa=round(kappa, 3), raw_agreement=round(raw_agreement, 3),
                n=len(graded), judge_version=judge.JUDGE_VERSION)
    return kappa


# --------------------------------------------------------------------------- #
# Offline vs online — the two eval regimes                                     #
# --------------------------------------------------------------------------- #
def offline_regression_gate(hybrid_metrics, tr) -> bool:
    """Offline eval = run the golden set as a CI gate; BLOCK on regression vs baseline.

    WHY offline first: it's the cheap pre-ship safety net — deterministic, no live
    traffic, runs on every PR. We compare today's measured recall@k to a stored,
    reviewed baseline and FAIL the build if it dropped beyond tolerance. That is
    how you stop a silent retrieval regression from ever merging.
    """
    banner("OFFLINE EVAL — golden set as a CI REGRESSION GATE (block on regression)")
    baseline = json.loads((_HERE / "baseline.json").read_text())
    base_recall = baseline["metrics"]["recall@k"]
    tol = baseline["tolerance"]
    now_recall = hybrid_metrics["recall@k"]
    drop = base_recall - now_recall
    passed = drop <= tol

    print(f"system            : {baseline['system']}  (judge {baseline['judge_version']})")
    print(f"baseline recall@{baseline['k']} : {base_recall:.4f}   tolerance: {tol}")
    print(f"measured recall@{baseline['k']} : {now_recall:.4f}   delta: {-drop:+.4f}")
    print(f"\n  GATE: {'PASS' if passed else 'FAIL'} — "
          + ("within tolerance, safe to ship." if passed
             else "regression exceeds tolerance, BLOCK the merge."))

    # Show the gate has TEETH: a hypothetical regressed candidate would be blocked.
    hypothetical = now_recall - 0.10
    blocked = (base_recall - hypothetical) > tol
    print(f"\n  (sanity: a candidate at recall@{baseline['k']}={hypothetical:.4f} would "
          f"{'FAIL/block' if blocked else 'pass'} — the gate isn't a rubber stamp.)")
    tr.log_step("offline_gate", baseline_recall=base_recall, measured_recall=round(now_recall, 4),
                tolerance=tol, passed=passed)
    return passed


def online_drift_monitor(corpus_chunks, tr) -> None:
    """Online eval = sample a live traffic stream + synthetic feedback; catch DISTRIBUTION DRIFT.

    WHY online is different: offline only knows the queries you anticipated. Live
    traffic shifts — users ask things your corpus can't answer. You usually have
    NO ground-truth labels online, so you lean on label-free signals: retrieval
    confidence (max cosine) and user feedback. A window where confidence collapses
    and thumbs-down spikes is drift — the thing offline eval structurally cannot see.
    """
    banner("ONLINE EVAL — live traffic stream + feedback, catch DISTRIBUTION DRIFT")
    # Build a dense store purely for the label-free confidence signal (no LLM).
    store = DenseStore.from_chunks(corpus_chunks)
    CONF_THRESHOLD = 0.60  # below this max-cosine, retrieval found nothing on-topic
    # (measured at build time: in-distribution SRE queries score >=0.67; off-topic <=0.51)

    def confidence(q: str) -> float:
        return store.search(q, k=1)[0].score

    # Two windows of "live" traffic. Window A = normal SRE ops. Window B = a drift
    # event: users start asking off-domain questions the corpus can't serve.
    window_a = [
        "why is my service pegging CPU", "disk is full and writes are failing",
        "TLS handshake failing, cert expired", "database connection pool exhausted",
        "message queue backlog keeps growing",
    ]
    window_b = [
        "p99 latency spiked but CPU is fine",       # still in-domain
        "best sourdough bread recipe for beginners",  # drift: off-domain
        "cheap all-inclusive beach vacation in Italy",  # drift
        "how do I knit a wool scarf step by step",   # drift
        "recommend a good sci-fi movie for tonight",  # drift
    ]

    def run_window(name: str, queries: list[str]) -> dict:
        print(f"\n  {name}:")
        low = 0
        thumbs_down = 0
        for q in queries:
            c = confidence(q)
            flagged = c < CONF_THRESHOLD
            # Synthetic feedback: a low-confidence retrieval yields a bad answer the
            # user thumbs-down. This models the label-free signal you DO get online.
            fb = "👎" if flagged else "👍"
            low += flagged
            thumbs_down += flagged
            print(f"    conf={c:.3f} {'LOW ' if flagged else '    '} {fb}  {q}")
        n = len(queries)
        return {"low_conf_rate": low / n, "thumbs_down_rate": thumbs_down / n, "mean_flagged": low}

    print(f"Monitor: flag any query with retrieval confidence < {CONF_THRESHOLD}; alarm if the")
    print("low-confidence RATE in a window jumps vs the healthy baseline window.")
    a = run_window("WINDOW A (healthy traffic)", window_a)
    b = run_window("WINDOW B (later — traffic drifted off-domain)", window_b)

    print(f"\n  window A low-confidence rate = {a['low_conf_rate']:.0%}   (baseline)")
    print(f"  window B low-confidence rate = {b['low_conf_rate']:.0%}")
    drift = b["low_conf_rate"] - a["low_conf_rate"] >= 0.4  # big jump => drift
    print(f"\n  DRIFT ALARM: {'RAISED' if drift else 'quiet'} — "
          + ("low-confidence + thumbs-down rate spiked, traffic no longer matches the corpus.\n"
             "  Action: sample these queries, label them, and feed the gaps back into golden.jsonl\n"
             "  (the safety/eval flywheel — folder 07). Offline eval would NEVER have seen this."
             if drift else "distribution looks stable."))
    tr.log_step("online_drift", window_a_low=a["low_conf_rate"], window_b_low=b["low_conf_rate"],
                drift_alarm=drift, threshold=CONF_THRESHOLD)


# --------------------------------------------------------------------------- #
# main — narrate the whole pyramid in order                                   #
# --------------------------------------------------------------------------- #
def main() -> None:
    print("AgentEval · 03_eval_hierarchy — the evaluation pyramid, every level runnable")
    print("Reading: corpus + golden set from 00_shared; judge = copilot (one-shot, pinned).")

    # Build the shared inputs once (all deterministic, no LLM).
    docs = load_corpus()
    by_id = doc_index(docs)
    golden = load_golden()
    human = json.loads((_HERE / "human_labels.json").read_text())
    # Whole-document retrieval (one vector per doc), matching the headline bake-off.
    chunks = [SimpleNamespace(doc_id=d.id, index=0, text=d.text) for d in docs]
    bm25 = BM25Index(chunks)
    dense = DenseStore.from_chunks(chunks)
    hybrid = HybridRetriever(bm25, dense)
    print(f"Loaded {len(docs)} docs, {len(golden)} golden rows, {len(human['labels'])} human labels.")

    tr = start_trace("eval_hierarchy", n_docs=len(docs), n_golden=len(golden))

    # Levels 1-2 + offline + online are LLM-free; levels 3-4 use the judge.
    level1_reference(golden, tr)
    hybrid_metrics = level2_task_verifiable(golden, hybrid, bm25, dense, by_id, tr)

    # Judge phase (copilot). Grade the calibration set once, reuse for L3 + L4.
    graded = judge_human_set(human)
    kappa = None
    if graded is not None:
        level3_llm_judge(graded, human, tr)
        kappa = level4_human_calibration(graded, human, tr)
    else:
        banner("LEVELS 3-4 SKIPPED (copilot unavailable) — metric & offline/online levels still ran")

    # Offline then online — both pure metric code, always run.
    gate_passed = offline_regression_gate(hybrid_metrics, tr)
    online_drift_monitor(chunks, tr)

    # Closing summary: the one-line takeaways an interviewer wants to hear.
    banner("SUMMARY — the pyramid in one screen")
    print(f"L1 reference  : objective + free, but paraphrase-blind (exact_match rejected a correct reword).")
    print(f"L2 verifiable : retrieval recall@5={hybrid_metrics['recall@k']:.3f} | generation faithfulness | "
          f"executable parse — split + cheap.")
    print(f"L3 judge      : scales eval, but biased — handled verbosity/position/self-pref/drift explicitly.")
    if kappa is not None:
        print(f"L4 human      : judge-vs-human COHEN'S KAPPA = {kappa:.3f}  <-- the calibration receipt.")
    else:
        print(f"L4 human      : (skipped — copilot unavailable this run).")
    print(f"offline       : golden-set CI gate -> {'PASS' if gate_passed else 'FAIL'} (blocks regressions pre-ship).")
    print(f"online        : confidence+feedback drift monitor (catches what offline can't).")
    print("\n金句: \"LLM-as-judge lets eval scale, but it's a biased model itself — I calibrate it")
    print("       against a small human set and report kappa, and I pin the judge version.\"")

    tr.end(passed=gate_passed, kappa=round(kappa, 3) if kappa is not None else None)
    print(f"\n[trace] wrote {tr.path}")


if __name__ == "__main__":
    main()
