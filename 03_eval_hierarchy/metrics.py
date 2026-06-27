"""metrics.py — the LLM-free core of the evaluation pyramid (levels 1, 2, 4 math).

Purpose: implement every metric that does NOT need a model — reference-based
overlap (level 1), task-verifiable retrieval + generation metrics and an
executable-output check (level 2), and Cohen's kappa for judge-vs-human
agreement (level 4 calibration). Keeping these pure and dependency-light is the
point: cheap, deterministic, reproducible eval that runs in CI with no API key.

Interview concept: *the evaluation pyramid — climb it only as far as the task
forces you.* The base levels (string overlap, recall@k/MRR, lint/parse) are
objective and free; you spend an LLM judge (level 3, see judge.py) only where no
ground truth exists. This file is levels 1-2 + the level-4 agreement statistic.

Where it sits in the loop: the Learn/Validate lens — it scores the output of
Retrieve and Reason against the committed golden set (00_shared/corpus).

Maps to spec §5.2 (the hierarchy) and §4 (03_eval_hierarchy levels 1, 2, 4).

Note: faithfulness/answer-relevance here are deliberately *lexical proxies* (no
LLM, no NLI model) so the demo is robust offline — production would use an
entailment model or an LLM judge. The proxy is honest about what it measures:
grounding = answer tokens supported by retrieved context; relevance = answer
tokens that address the question. See each function's docstring.
"""

from __future__ import annotations

# Allow direct execution (`uv run python 03_eval_hierarchy/metrics.py`) for the
# __main__ self-test AND normal import from run.py. Run directly, this file has
# no parent package, so the `shared.*` import below would fail; we bootstrap the
# `shared` alias once. No-op when run.py already installed it.
if __package__ in (None, ""):
    import importlib
    import pathlib
    import sys

    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
    importlib.import_module("00_shared")

import math
import re

# Reuse the backbone's content-token tokenizer (lowercases, keeps identifiers
# like E1342 intact, drops stopwords) for the *semantic-proxy* metrics
# (faithfulness, answer-relevance) where conversational filler would only add
# noise. Reference-overlap (ROUGE) uses its own all-words tokenizer below,
# because ROUGE by definition counts every token, stopwords included.
from shared.retrieval.embed_light import tokenize as _content_tokens


# --------------------------------------------------------------------------- #
# Level 1 — reference-based overlap (exact match + ROUGE-style token overlap)  #
# --------------------------------------------------------------------------- #


def _words(text: str) -> list[str]:
    """Lowercase word tokenizer for ROUGE (keeps ALL words, including stopwords).

    WHY separate from the content tokenizer: ROUGE measures literal n-gram
    overlap, so dropping stopwords would change its definition. We only fold
    case and strip punctuation so "CPU." and "cpu" match.
    """
    return re.findall(r"[a-z0-9]+", text.lower())


def normalize_text(text: str) -> str:
    """Canonicalize for exact-match: lowercase, collapse whitespace, drop edge punctuation.

    WHY: raw string equality is too brittle to be useful even at level 1 — a
    trailing period or double space would fail an otherwise-identical answer.
    This is the *most generous* exact match still defensible as "exact".
    """
    return " ".join(_words(text))


def exact_match(pred: str, ref: str) -> bool:
    """True iff the normalized prediction equals the normalized reference.

    The cheapest, most objective metric there is — and the most brittle: it
    scores a perfectly correct paraphrase as 0. That blindness is exactly what
    the level-1 demo exposes (see run.py).
    """
    return normalize_text(pred) == normalize_text(ref)


def rouge1(pred: str, ref: str) -> dict[str, float]:
    """ROUGE-1 unigram overlap: precision, recall, F1 of shared word *counts*.

    WHY count-based (multiset) overlap, not set overlap: ROUGE rewards matching
    repeated terms and penalizes padding, which is closer to "did you say the
    same things" than a set intersection. F1 balances "did you cover the
    reference" (recall) against "did you add fluff" (precision).

    Trade-off being demonstrated: this is objective and free, but it rewards
    surface word reuse — a fluent paraphrase with synonyms scores low even when
    it is *more* correct. That is the ceiling of reference-based eval.
    """
    pred_w, ref_w = _words(pred), _words(ref)
    if not pred_w or not ref_w:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    # Multiset intersection: for each word, the min of its counts in pred & ref.
    from collections import Counter

    pred_c, ref_c = Counter(pred_w), Counter(ref_w)
    overlap = sum((pred_c & ref_c).values())
    precision = overlap / len(pred_w)
    recall = overlap / len(ref_w)
    f1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
    return {"precision": precision, "recall": recall, "f1": f1}


def rouge_l(pred: str, ref: str) -> float:
    """ROUGE-L F1 based on the longest common subsequence (order-aware overlap).

    WHY also offer ROUGE-L: unigram ROUGE ignores word order; LCS rewards
    answers that say things in the reference's *sequence*, a slightly stronger
    structural signal. Still purely lexical — it shares level 1's paraphrase
    blindness, which is the teaching point.
    """
    a, b = _words(pred), _words(ref)
    if not a or not b:
        return 0.0
    # Classic LCS dynamic program. O(len(a)*len(b)); answers are short so fine.
    dp = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            dp[i][j] = dp[i - 1][j - 1] + 1 if a[i - 1] == b[j - 1] else max(dp[i - 1][j], dp[i][j - 1])
    lcs = dp[len(a)][len(b)]
    precision, recall = lcs / len(a), lcs / len(b)
    return 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)


# --------------------------------------------------------------------------- #
# Level 2a — task-verifiable RETRIEVAL metrics (vs golden relevant_doc_ids)    #
# --------------------------------------------------------------------------- #
#
# These score the Retrieve stage against ground-truth relevant doc ids. They
# answer "did we fetch the right facts", which is independent of "did we write a
# good answer" — separating the two is the whole §3.3/§5.2 lesson (a retriever
# can succeed while generation fails, or vice versa).


def recall_at_k(retrieved: list[str], relevant: list[str], k: int) -> float:
    """Fraction of relevant docs found in the top-k. The "did we miss facts?" metric.

    WHY recall (not precision) is the headline retrieval metric for RAG: a
    missing relevant doc is unrecoverable downstream — the generator can't cite
    what it never saw — whereas an extra irrelevant doc can be filtered. Recall
    bounds the best answer the rest of the pipeline could possibly produce.
    """
    rel = set(relevant)
    if not rel:
        return 0.0
    return len(rel & set(retrieved[:k])) / len(rel)


def precision_at_k(retrieved: list[str], relevant: list[str], k: int) -> float:
    """Fraction of the top-k that are relevant. The "how much noise?" metric.

    Complements recall: high recall with low precision means the generator must
    wade through distractors (token cost + a chance to be misled).
    """
    if k == 0:
        return 0.0
    rel = set(relevant)
    return len([d for d in retrieved[:k] if d in rel]) / k


def mrr(retrieved: list[str], relevant: list[str]) -> float:
    """Mean Reciprocal Rank for one query: 1/(rank of first relevant doc).

    WHY MRR alongside recall: recall ignores *order*. MRR rewards putting a
    relevant doc first — which matters when the generator is told to trust the
    top hit, or when a reranker truncates aggressively. 0 if none retrieved.
    """
    rel = set(relevant)
    for i, doc in enumerate(retrieved):
        if doc in rel:
            return 1.0 / (i + 1)
    return 0.0


def ndcg_at_k(retrieved: list[str], relevant: list[str], k: int) -> float:
    """Normalized Discounted Cumulative Gain @k (binary relevance).

    WHY nDCG on top of MRR: MRR only credits the *first* hit; nDCG credits every
    relevant doc but discounts it by log-rank, so a method that ranks ALL the
    relevant docs high beats one that nails only the first. Normalized to [0,1]
    against the ideal ordering so it's comparable across queries.
    """
    rel = set(relevant)
    # DCG: each relevant doc contributes 1/log2(rank+1) (binary gain).
    dcg = sum(1.0 / math.log2(i + 2) for i, doc in enumerate(retrieved[:k]) if doc in rel)
    # Ideal DCG: all relevant docs packed into the top positions.
    ideal = sum(1.0 / math.log2(i + 2) for i in range(min(len(rel), k)))
    return dcg / ideal if ideal else 0.0


def dedup_doc_ids(hits) -> list[str]:
    """Collapse chunk-level Hits to first-seen doc ids (preserving rank order).

    WHY: the retrievers return per-chunk Hits, but recall@k/MRR are defined over
    *documents*. We keep the first occurrence of each doc so its best rank wins.
    """
    seen: list[str] = []
    for h in hits:
        if h.doc_id not in seen:
            seen.append(h.doc_id)
    return seen


def evaluate_retrieval(search_fn, rows, k: int = 5) -> dict:
    """Aggregate mean recall@k / MRR / nDCG@k for a retriever over golden rows.

    This is the reusable level-2a harness: hand it any retriever as a function
    `query -> ranked list[doc_id]` and the golden rows, and it returns the mean
    metrics. WHY a function-of-search_fn: it stays retriever-agnostic, so the same
    harness scores light, dense, hybrid, or a regressed candidate — which is
    exactly what the offline regression gate (run.py) needs to compare methods.

    Rows without `relevant_doc_ids` (pure generation rows) are skipped, since
    retrieval metrics are undefined without ground-truth relevant docs.

    Returns: {"recall@k", "mrr", "ndcg@k", "n"} (n = rows actually scored).
    """
    n = 0
    r_sum = m_sum = nd_sum = 0.0
    for row in rows:
        if not row.relevant_doc_ids:
            continue
        ranked = search_fn(row.query)
        r_sum += recall_at_k(ranked, row.relevant_doc_ids, k)
        m_sum += mrr(ranked, row.relevant_doc_ids)
        nd_sum += ndcg_at_k(ranked, row.relevant_doc_ids, k)
        n += 1
    if n == 0:
        return {"recall@k": 0.0, "mrr": 0.0, "ndcg@k": 0.0, "n": 0}
    return {"recall@k": r_sum / n, "mrr": m_sum / n, "ndcg@k": nd_sum / n, "n": n}


# --------------------------------------------------------------------------- #
# Level 2b — task-verifiable GENERATION metrics (lexical proxies, no LLM)      #
# --------------------------------------------------------------------------- #


def faithfulness(answer: str, context_texts: list[str]) -> float:
    """Proxy for grounding: fraction of answer content-tokens present in the context.

    The question it answers: "is the answer supported by what we retrieved, or
    did the model make things up?" An unfaithful (hallucinated) answer uses
    tokens that appear nowhere in the retrieved docs and scores low.

    WHY a lexical proxy here: real faithfulness uses an NLI/entailment model or
    an LLM judge (level 3), but those need a model. This token-grounding proxy
    is free, deterministic, and good enough to *demonstrate the concept* and
    catch a blatantly hallucinated answer (see run.py). Trade-off: it can't tell
    a correctly-paraphrased grounded claim from an ungrounded one — that's why
    level 3 exists.
    """
    ans = _content_tokens(answer)
    if not ans:
        return 0.0
    supported = set()
    for ctx in context_texts:
        supported |= set(_content_tokens(ctx))
    grounded = [t for t in ans if t in supported]
    return len(grounded) / len(ans)


def answer_relevance(answer: str, question: str) -> float:
    """Proxy for on-topic-ness: fraction of QUESTION content-tokens the answer addresses.

    The question it answers: "did the answer engage with what was asked, or is it
    a fluent dodge?" A long answer that never mentions the question's key terms
    scores low — the basis of the verbosity-bias demo (length != relevance).

    Same proxy caveat as faithfulness: lexical, not semantic. Honest about it.
    """
    q = set(_content_tokens(question))
    if not q:
        return 0.0
    ans = set(_content_tokens(answer))
    return len(q & ans) / len(q)


# --------------------------------------------------------------------------- #
# Level 2c — executable-output check (ground truth = does it parse/lint?)      #
# --------------------------------------------------------------------------- #


def check_yaml_config(text: str, required_keys: list[str]) -> dict:
    """Validate a generated config the way a CI linter would: parse + required keys.

    This is the strongest, cheapest kind of eval — *executable* ground truth. If
    the model emits a config, you don't ask a judge whether it's good; you parse
    it and check it has the keys the system needs. Either it loads or it doesn't.

    WHY this belongs in the pyramid: whenever the output is verifiable by running
    it (config, SQL, code, JSON), prefer that over any subjective metric — it is
    objective AND catches the failures that actually break production.

    Returns {ok, errors, parsed}. Strips a leading ```yaml fence the model may add.
    """
    errors: list[str] = []
    cleaned = text.strip()
    # Models love to wrap configs in ```yaml fences; strip them before parsing.
    fence = re.search(r"```(?:yaml|yml)?\s*(.+?)```", cleaned, re.DOTALL)
    if fence:
        cleaned = fence.group(1).strip()

    try:
        import yaml  # pyyaml is already a repo dependency

        parsed = yaml.safe_load(cleaned)
    except Exception as e:  # any parse error => the artifact is unusable
        return {"ok": False, "errors": [f"YAML parse error: {e}"], "parsed": None}

    if not isinstance(parsed, dict):
        return {"ok": False, "errors": ["top-level YAML is not a mapping"], "parsed": parsed}

    # Required-key check: the executable contract the downstream system expects.
    for key in required_keys:
        if key not in parsed:
            errors.append(f"missing required key: {key!r}")
    return {"ok": not errors, "errors": errors, "parsed": parsed}


# --------------------------------------------------------------------------- #
# Level 4 — judge-vs-human agreement (Cohen's kappa)                           #
# --------------------------------------------------------------------------- #


def cohen_kappa(labels_a: list, labels_b: list) -> float:
    """Cohen's kappa: chance-corrected agreement between two labelers.

    WHY kappa, not raw % agreement: if 90% of answers are "good", two labelers
    who both always say "good" agree 90% of the time while sharing *zero* real
    signal. Kappa subtracts that expected-by-chance agreement:
        kappa = (p_observed - p_chance) / (1 - p_chance)
    1.0 = perfect, 0 = no better than chance, <0 = worse than chance.

    This is the level-4 calibration number: it tells you whether your LLM judge
    actually tracks human judgment or just inherited the label prior. An
    uncalibrated judge is "just another unevaluated model."

    Args: two equal-length lists of categorical labels (judge vs human).
    """
    if len(labels_a) != len(labels_b) or not labels_a:
        raise ValueError("cohen_kappa needs two non-empty equal-length label lists")
    n = len(labels_a)
    categories = set(labels_a) | set(labels_b)

    # Observed agreement: fraction of items where the two labelers match.
    p_observed = sum(1 for a, b in zip(labels_a, labels_b) if a == b) / n

    # Expected (chance) agreement: sum over categories of P_a(cat)*P_b(cat),
    # i.e. how often they'd coincide if each labeled independently at their own
    # marginal rates.
    p_chance = 0.0
    for cat in categories:
        pa = labels_a.count(cat) / n
        pb = labels_b.count(cat) / n
        p_chance += pa * pb

    if p_chance == 1.0:  # both labelers used a single constant label -> undefined
        return 1.0 if p_observed == 1.0 else 0.0
    return (p_observed - p_chance) / (1 - p_chance)


if __name__ == "__main__":
    # Self-test (no LLM): exercise each metric on a tiny hand-checkable example.
    # Run: uv run python 03_eval_hierarchy/metrics.py
    ref = "Profile hot threads, shed load, and roll back the bad deploy."
    paraphrase = "Find the CPU-heavy threads, reduce traffic, and revert the regressing release."
    print("[level 1] exact_match(paraphrase) =", exact_match(paraphrase, ref), "(blind to paraphrase)")
    print("[level 1] rouge1(paraphrase).f1   =", round(rouge1(paraphrase, ref)["f1"], 3))
    print("[level 1] rouge1(copy).f1         =", round(rouge1(ref, ref)["f1"], 3))

    retrieved = ["cpu_saturation_runbook", "cpu_cooler_buying_guide", "postmortem_cpu_runaway"]
    relevant = ["cpu_saturation_runbook", "postmortem_cpu_runaway", "alert_high_cpu"]
    print("[level 2] recall@3 =", round(recall_at_k(retrieved, relevant, 3), 3),
          " mrr =", round(mrr(retrieved, relevant), 3),
          " ndcg@3 =", round(ndcg_at_k(retrieved, relevant, 3), 3))

    cfg = "api_key: x\nlogs_enabled: true\n"
    print("[level 2] check_yaml_config =", check_yaml_config(cfg, ["api_key", "logs_enabled"])["ok"])

    judge = ["good", "good", "bad", "good", "bad", "good"]
    human = ["good", "bad", "bad", "good", "bad", "good"]
    print("[level 4] cohen_kappa(judge, human) =", round(cohen_kappa(judge, human), 3))
