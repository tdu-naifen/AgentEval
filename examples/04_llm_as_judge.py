"""
Example 4: LLM-as-Judge Evaluation (Langfuse v4)
==================================================
Learn: Use one LLM to score another LLM's output — automated quality eval.

Run:  uv run python examples/04_llm_as_judge.py
"""

import json
from langfuse import observe
from shared import get_client, get_model, get_langfuse

client = get_client()
model = get_model()
lf = get_langfuse()

JUDGE_PROMPT = """\
You are an evaluation judge. Score the ANSWER for the given QUESTION.

Criteria:
- Correctness: Is the answer factually correct?
- Relevance: Does it directly address the question?
- Conciseness: Is it brief without unnecessary info?

Score each criterion 1-5. Output ONLY valid JSON:
{"correctness": <int>, "relevance": <int>, "conciseness": <int>, "reasoning": "<brief>"}
"""

TEST_QUESTIONS = [
    "Explain what a neural network is.",
    "What causes rain?",
    "How does photosynthesis work?",
]


@observe(name="generate_answer")
def generate_answer(question: str) -> str:
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": "Answer clearly in 2-3 sentences."},
            {"role": "user", "content": question},
        ],
    )
    return resp.choices[0].message.content


@observe(name="judge_answer")
def judge_answer(question: str, answer: str) -> dict:
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": JUDGE_PROMPT},
            {"role": "user", "content": f"QUESTION: {question}\n\nANSWER: {answer}"},
        ],
    )
    raw = resp.choices[0].message.content
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        if "```" in raw:
            raw = raw.split("```")[1].strip()
            if raw.startswith("json"):
                raw = raw[4:].strip()
            return json.loads(raw)
        return {"correctness": 0, "relevance": 0, "conciseness": 0, "reasoning": f"Parse error: {raw[:100]}"}


@observe(name="eval_pipeline")
def eval_with_judge(question: str) -> dict:
    answer = generate_answer(question)
    scores = judge_answer(question, answer)

    trace_id = lf.get_current_trace_id()
    for criterion in ["correctness", "relevance", "conciseness"]:
        if criterion in scores:
            lf.create_score(
                trace_id=trace_id,
                name=f"judge_{criterion}",
                value=float(scores[criterion]),
                comment=scores.get("reasoning", ""),
            )

    return {"question": question, "answer": answer, "scores": scores}


if __name__ == "__main__":
    print(f"Running LLM-as-Judge with model: {model}\n")

    all_scores = {"correctness": [], "relevance": [], "conciseness": []}

    for q in TEST_QUESTIONS:
        result = eval_with_judge(q)
        print(f"Q: {q}")
        print(f"A: {result['answer'][:100]}...")
        print(f"   Scores: {result['scores']}\n")

        for k in all_scores:
            if k in result["scores"]:
                all_scores[k].append(result["scores"][k])

    print("--- Averages ---")
    for k, v in all_scores.items():
        if v:
            print(f"  {k}: {sum(v)/len(v):.1f}/5")

    lf.flush()
    print("\n✓ Check Langfuse UI → Traces → see judge scores per trace!")
