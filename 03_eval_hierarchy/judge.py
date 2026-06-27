"""judge.py — LLM-as-judge (level 3) with its failure modes made visible.

Purpose: score an answer with copilot acting as a rubric grader, AND demonstrate
the biases that make a naive judge untrustworthy — position bias, verbosity bias,
self-preference — together with the concrete mitigation for each. Seeded from the
recoverable prior example `examples/04_llm_as_judge.py` (the JUDGE_PROMPT idea),
adapted to the `shared.llm` facade with schema-validated structured output.

Interview concept: *LLM-as-judge lets eval scale past human labeling, but the
judge is itself a biased model — so you engineer around its biases and then
calibrate it (level 4).* This is §5.3 in full.

Where it sits in the loop: the Validate/Learn stage for outputs that have NO
ground-truth string — open-ended answers a reference metric (level 1-2) can't
grade. We pin transport="oneshot" for reproducibility (§5 determinism).

Maps to spec §5.3 (judge failure modes + mitigations) and §4 (03_eval_hierarchy
level 3).

Note: every public function makes ONE copilot call per judgment at most, and the
demo judges only a handful of pairs — copilot calls cost latency/quota (API.md).
The metric levels (metrics.py) need no model; only this file does.
"""

from __future__ import annotations

# Bootstrap the `shared` alias if run directly (mirrors the backbone modules).
if __package__ in (None, ""):
    import importlib
    import pathlib
    import sys

    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
    importlib.import_module("00_shared")

from shared.llm import ask_json

# Pin the judge "version" in the prompt itself. WHY: a judge is only a stable
# measurement instrument if its prompt/criteria are frozen — silently editing the
# rubric is "judge drift", and two scores graded by different judge versions are
# not comparable. We stamp the version into every result so a regression gate can
# refuse to compare across versions (see run.py offline gate).
JUDGE_VERSION = "rubric-judge-v1"

# The judge schema: a bounded integer score + terse reasoning. Bounding the score
# (not free text) is what makes judgments aggregatable and comparable.
_SCORE_SCHEMA = {
    "type": "object",
    "properties": {
        "score": {"type": "integer", "minimum": 1, "maximum": 5},
        "reasoning": {"type": "string"},
    },
    "required": ["score", "reasoning"],
}

# The rubric instruction shared by single-answer grading. Two constraints here are
# deliberate mitigations, not boilerplate:
#   1) "judge ONLY on the criteria ... ignore length" -> verbosity-bias mitigation
#      (without it, judges systematically reward longer answers).
#   2) the fixed criteria + version stamp -> anti-drift (frozen instrument).
_RUBRIC_PREAMBLE = (
    f"You are a strict evaluation judge ({JUDGE_VERSION}). Score the ANSWER to the "
    "QUESTION on a 1-5 integer scale using ONLY these criteria: factual "
    "correctness, direct relevance to the question, and actionable specificity. "
    "Judge ONLY on those criteria. Do NOT reward an answer for being longer, more "
    "verbose, or more confident — a concise correct answer must outscore a long "
    "padded one. Penalize fabrication not supported by the question's domain."
)


def judge_answer(question: str, answer: str, *, rubric: str | None = None) -> dict:
    """Grade one answer 1-5 against the rubric. The core LLM-as-judge call.

    WHY structured output via ask_json: a bounded integer score is aggregatable
    and comparable across answers; free-text "it's pretty good" is not. The
    schema also forces the judge to commit to a number, not hedge.

    Args:
        question: the user question being answered.
        answer: the answer text to grade.
        rubric: optional per-row grading rubric from the golden set; appended so
            the judge grades against the *intended* criteria for that question.

    Returns: {"score": int, "reasoning": str, "judge_version": str}.
    """
    extra = f"\n\nAdditional rubric for THIS question:\n{rubric}" if rubric else ""
    prompt = (
        f"{_RUBRIC_PREAMBLE}{extra}\n\n"
        f"QUESTION:\n{question}\n\nANSWER:\n{answer}\n\n"
        "Return your score and a one-sentence justification."
    )
    # transport="oneshot": a stateless, deterministic call is the right shape for
    # a judge — no session memory should leak between gradings (reproducibility).
    out = ask_json(prompt, _SCORE_SCHEMA, transport="oneshot")
    out["judge_version"] = JUDGE_VERSION
    return out


def judge_pairwise(question: str, answer_a: str, answer_b: str) -> dict:
    """Ask the judge which of two answers is better — ONCE, in the given A,B order.

    Pairwise (A-vs-B) judging is often more reliable than absolute 1-5 scoring
    because relative comparison is easier than calibrated scoring. BUT it has a
    notorious flaw: **position bias** — judges favor whichever answer is shown
    first (or second) regardless of content. This raw call exposes that; the
    mitigation is `judge_pairwise_debiased` below.

    Returns: {"winner": "A"|"B"|"tie", "reasoning": str}.
    """
    schema = {
        "type": "object",
        "properties": {
            "winner": {"type": "string", "enum": ["A", "B", "tie"]},
            "reasoning": {"type": "string"},
        },
        "required": ["winner", "reasoning"],
    }
    prompt = (
        f"You are an evaluation judge ({JUDGE_VERSION}). Two answers to the same "
        "question are given. Decide which better satisfies factual correctness, "
        "relevance, and actionable specificity. Judge on content ONLY — ignore "
        "which answer is longer or appears first.\n\n"
        f"QUESTION:\n{question}\n\n"
        f"ANSWER A:\n{answer_a}\n\nANSWER B:\n{answer_b}\n\n"
        "Reply with the winner (A, B, or tie) and a one-sentence reason."
    )
    out = ask_json(prompt, schema, transport="oneshot")
    out["judge_version"] = JUDGE_VERSION
    return out


def judge_pairwise_debiased(question: str, answer_x: str, answer_y: str) -> dict:
    """Position-bias-robust pairwise judgment: run BOTH orders, reconcile.

    THE MITIGATION for position bias: present (X first, Y second) AND (Y first,
    X second), then combine. If the judge picks the same *content* answer in both
    orders, that's a robust win. If its verdict flips with position, the judge was
    voting on position, not quality -> we return "tie" (and flag it). Averaging
    over orders cancels a symmetric position preference.

    WHY this matters in an interview: it's the single most important LLM-judge
    fix and it's cheap (2 calls). Returns the reconciled winner mapped back to X/Y
    plus the raw both-order verdicts so the demo can SHOW the flip.

    Returns: {"winner": "X"|"Y"|"tie", "order1": ..., "order2": ..., "flipped": bool}.
    """
    # Order 1: X is "A", Y is "B".
    r1 = judge_pairwise(question, answer_x, answer_y)
    # Order 2: swap — Y is "A", X is "B". A position-blind judge must now pick "B"
    # to still prefer X.
    r2 = judge_pairwise(question, answer_y, answer_x)

    # Translate each order's A/B verdict into a vote for X or Y (content identity).
    def to_xy(verdict: str, x_is_a: bool) -> str:
        if verdict == "tie":
            return "tie"
        chose_a = verdict == "A"
        # X wins if (X was A and judge chose A) or (X was B and judge chose B).
        return "X" if chose_a == x_is_a else "Y"

    vote1 = to_xy(r1["winner"], x_is_a=True)
    vote2 = to_xy(r2["winner"], x_is_a=False)

    flipped = vote1 != vote2  # verdict changed with position => position bias caught
    # Reconcile: agree -> that winner; disagree (flip) -> tie, because we cannot
    # trust a verdict the judge couldn't reproduce under a swap.
    winner = vote1 if vote1 == vote2 else "tie"
    return {"winner": winner, "order1": vote1, "order2": vote2, "flipped": flipped}


if __name__ == "__main__":
    # Self-test: one real grading call + one debiased pairwise call. Costs 3
    # copilot calls total. Run: uv run python 03_eval_hierarchy/judge.py
    q = "How do I respond to a CPU saturation incident?"
    good = "Profile hot threads, separate a code regression from real demand, shed or scale load, and roll back the regressing deploy."
    weak = "Make sure your CPU cooler is properly installed and consider buying a better one for more airflow."
    print("[judge] grade good answer:", judge_answer(q, good))
    print("[judge] grade weak answer:", judge_answer(q, weak))
    print("[judge] debiased pairwise (good vs weak):", judge_pairwise_debiased(q, good, weak))
