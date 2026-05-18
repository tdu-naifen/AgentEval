"""
Example 3: Dataset Evaluation (Langfuse v4)
=============================================
Learn: Create datasets, run experiments with evaluators, compare runs.

Run:  uv run python examples/03_dataset_eval.py
"""

from langfuse import observe, Evaluation
from shared import get_client, get_model, get_langfuse

client = get_client()
model = get_model()
lf = get_langfuse()

DATASET_NAME = "qa-eval-v1"
TEST_CASES = [
    {"input": "What is the capital of France?", "expected": "Paris"},
    {"input": "What is 2 + 2?", "expected": "4"},
    {"input": "Who wrote Romeo and Juliet?", "expected": "Shakespeare"},
    {"input": "What color is the sky on a clear day?", "expected": "Blue"},
]


def setup_dataset():
    lf.create_dataset(name=DATASET_NAME)
    for i, tc in enumerate(TEST_CASES):
        lf.create_dataset_item(
            dataset_name=DATASET_NAME,
            input={"question": tc["input"]},
            expected_output=tc["expected"],
            id=f"qa-{i}",
        )
    print(f"✓ Dataset '{DATASET_NAME}' ready with {len(TEST_CASES)} items")


@observe()
def answer_question(question: str) -> str:
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": "Answer concisely in a few words."},
            {"role": "user", "content": question},
        ],
    )
    return resp.choices[0].message.content


def task(item):
    """Task function: receives DatasetItem, returns output."""
    return answer_question(item.input["question"])


def contains_expected(output, expected_output, **kwargs):
    """Evaluator: returns an Evaluation object."""
    score = 1.0 if str(expected_output).lower() in str(output).lower() else 0.0
    return Evaluation(name="contains_expected", value=score)


if __name__ == "__main__":
    setup_dataset()
    print(f"\nRunning experiment with model: {model}\n")

    dataset = lf.get_dataset(DATASET_NAME)

    result = lf.run_experiment(
        name=DATASET_NAME,
        run_name=f"run-{model}",
        data=dataset.items,
        task=task,
        evaluators=[contains_expected],
    )

    print(result.format())
    print(f"\n✓ Check Langfuse UI → Datasets → {DATASET_NAME} to compare runs!")
    lf.flush()
