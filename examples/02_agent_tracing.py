"""
Example 2: Multi-step Agent with Tool Calls (Langfuse v4)
===========================================================
Learn: How to trace an agent loop with tool-use, each step as a span.

Run:  uv run python examples/02_agent_tracing.py
"""

import json
from langfuse import observe
from shared import get_client, get_model, get_langfuse

client = get_client()
model = get_model()
lf = get_langfuse()

# -- Fake tools the agent can call --

TOOLS_SPEC = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get current weather for a city",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_population",
            "description": "Get population of a city",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    },
]

FAKE_DATA = {
    "get_weather": lambda city: f"22°C, sunny in {city}",
    "get_population": lambda city: f"{city} has ~8.3 million people",
}


@observe(name="tool_execution")
def execute_tool(name: str, args: dict) -> str:
    fn = FAKE_DATA.get(name, lambda **_: "Unknown tool")
    return fn(**args)


@observe(name="llm_call")
def call_llm(messages: list) -> object:
    return client.chat.completions.create(
        model=model,
        messages=messages,
        tools=TOOLS_SPEC,
    )


@observe(name="agent_loop")
def run_agent(question: str) -> str:
    """Simple ReAct-style agent loop — max 5 iterations."""
    messages = [
        {"role": "system", "content": "You are a helpful assistant. Use tools when needed."},
        {"role": "user", "content": question},
    ]

    for i in range(5):
        resp = call_llm(messages)
        msg = resp.choices[0].message

        if not msg.tool_calls:
            print(f"  [step {i+1}] Final answer")
            return msg.content

        messages.append(msg)
        for tc in msg.tool_calls:
            args = json.loads(tc.function.arguments)
            print(f"  [step {i+1}] Calling {tc.function.name}({args})")
            result = execute_tool(tc.function.name, args)
            messages.append({
                "role": "tool",
                "tool_call_id": tc.id,
                "content": result,
            })

    return "Max iterations reached"


if __name__ == "__main__":
    question = "What's the weather and population of Tokyo?"
    print(f"Q: {question}\n")
    answer = run_agent(question)
    print(f"\nA: {answer}")
    lf.flush()
    print("\n✓ Check Langfuse UI → see agent_loop > llm_call + tool_execution spans!")
