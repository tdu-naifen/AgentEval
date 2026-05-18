"""
Example 5: Prompt Management (Langfuse v4)
============================================
Learn: Version-controlled prompts in Langfuse, A/B testing different prompts.

Run:  uv run python examples/05_prompt_management.py
"""

from langfuse import observe
from shared import get_client, get_model, get_langfuse

client = get_client()
model = get_model()
lf = get_langfuse()

PROMPT_NAME = "qa-system-prompt"


def setup_prompts():
    lf.create_prompt(
        name=PROMPT_NAME,
        prompt="Answer the user's question.",
        labels=["production"],
        type="text",
    )
    print("  ✓ v1 (basic) created")

    lf.create_prompt(
        name=PROMPT_NAME,
        prompt=(
            "You are a knowledgeable and friendly tutor. "
            "Answer the user's question in 2-3 clear sentences. "
            "If you're unsure, say so honestly."
        ),
        labels=["staging"],
        type="text",
    )
    print("  ✓ v2 (tutor persona) created")


@observe()
def ask_with_managed_prompt(question: str, label: str = "production") -> str:
    prompt = lf.get_prompt(PROMPT_NAME, label=label)
    system_msg = prompt.compile()

    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_msg},
            {"role": "user", "content": question},
        ],
    )
    return resp.choices[0].message.content


if __name__ == "__main__":
    print("Setting up prompts...\n")
    setup_prompts()

    question = "Why is the sky blue?"

    print(f"\n--- production prompt ---")
    a1 = ask_with_managed_prompt(question, label="production")
    print(f"A: {a1}\n")

    print(f"--- staging prompt ---")
    a2 = ask_with_managed_prompt(question, label="staging")
    print(f"A: {a2}\n")

    lf.flush()
    print("✓ Check Langfuse UI:")
    print("  → Prompts: see both versions with labels")
    print("  → Traces: see which prompt version each trace used")
