"""
Example 1: Basic Tracing (Langfuse v4)
========================================
Learn: @observe() decorator, nested spans, generation tracking with model + usage.

Run:  uv run python examples/01_basic_tracing.py
Then: Open http://localhost:3100 → Traces to see the result.
"""

from langfuse import observe
from shared import get_client, get_model, get_langfuse

client = get_client()
model = get_model()
lf = get_langfuse()


@observe(as_type="generation", name="summarize")
def summarize(text: str) -> str:
    """Step 1: summarize a long text."""
    messages = [
        {"role": "system", "content": "Summarize the following text in 1-2 sentences."},
        {"role": "user", "content": text},
    ]
    resp = client.chat.completions.create(model=model, messages=messages)

    # Report model + usage so Langfuse can track latency & cost
    lf.update_current_generation(
        model=model,
        input=messages,
        output=resp.choices[0].message.content,
        usage_details={
            "input_tokens": resp.usage.prompt_tokens if resp.usage else 0,
            "output_tokens": resp.usage.completion_tokens if resp.usage else 0,
        },
    )
    return resp.choices[0].message.content


@observe(as_type="generation", name="translate")
def translate(text: str, lang: str = "Chinese") -> str:
    """Step 2: translate the summary."""
    messages = [
        {"role": "system", "content": f"Translate to {lang}. Output translation only."},
        {"role": "user", "content": text},
    ]
    resp = client.chat.completions.create(model=model, messages=messages)

    lf.update_current_generation(
        model=model,
        input=messages,
        output=resp.choices[0].message.content,
        usage_details={
            "input_tokens": resp.usage.prompt_tokens if resp.usage else 0,
            "output_tokens": resp.usage.completion_tokens if resp.usage else 0,
        },
    )
    return resp.choices[0].message.content


@observe()
def summarize_and_translate(text: str) -> str:
    """Root trace — nests the two child spans."""
    summary = summarize(text)
    print(f"Summary: {summary}")
    translation = translate(summary)
    print(f"Translation: {translation}")
    return translation


if __name__ == "__main__":
    sample = (
        "Langfuse is an open source LLM engineering platform. "
        "It provides tracing, prompt management, evaluations, and datasets "
        "for teams building AI-powered applications. It supports multiple "
        "LLM providers and can be self-hosted with Docker."
    )
    result = summarize_and_translate(sample)
    print(f"\nFinal: {result}")

    lf.flush()
    print("\n✓ Check Langfuse UI → Model Latencies should now show data!")
