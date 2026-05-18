"""
Example 8b: Session-Aware Evaluation
======================================
Same eval as Example 7, but each eval run is grouped under a session_id.
Also evaluates multi-turn conversations where context carries across turns.

Run:  uv run python examples/08_eval_session.py
"""

import time
import uuid
from langfuse import Evaluation
from shared import get_langfuse, get_provider

lf = get_langfuse()
provider = get_provider()

from importlib.util import spec_from_file_location, module_from_spec
from pathlib import Path

spec = spec_from_file_location("agent", Path(__file__).parent / "08_langgraph_session.py")
agent_mod = module_from_spec(spec)
spec.loader.exec_module(agent_mod)

build_graph = agent_mod.build_graph
run_agent = agent_mod.run_agent

# ── Test: Multi-Turn Conversations ──────────────────────────────────

CONVERSATIONS = [
    {
        "name": "dev-workflow",
        "user_id": "eval-developer",
        "turns": [
            {"input": "Read the config.yaml file", "expected_tools": ["file_read"]},
            {"input": "What model is configured there?", "expected_tools": []},
            {"input": "Calculate 26 / 4", "expected_tools": ["calculator"]},
            {"input": "Search for LangGraph tutorials", "expected_tools": ["web_search"]},
        ],
    },
    {
        "name": "math-homework",
        "user_id": "eval-student",
        "turns": [
            {"input": "What is the square root of 144?", "expected_tools": ["calculator"]},
            {"input": "Now multiply that by pi", "expected_tools": ["calculator"]},
            {"input": "Explain what pi is", "expected_tools": []},
            {"input": "Search for the history of pi", "expected_tools": ["web_search"]},
        ],
    },
    {
        "name": "code-review",
        "user_id": "eval-reviewer",
        "turns": [
            {"input": "Show me what's in main.py", "expected_tools": ["file_read"]},
            {"input": "Run this code: print('hello world')", "expected_tools": ["run_code"]},
            {"input": "What does 'def' mean in Python?", "expected_tools": []},
            {"input": "Read data.json", "expected_tools": ["file_read"]},
        ],
    },
]


# ── Evaluators ───────────────────────────────────────────────────────

def eval_tool_selection(output, expected_output, **kwargs) -> Evaluation:
    expected = set(expected_output["tools"])
    actual = set(output.get("tools_used", []))

    if expected == actual:
        score = 1.0
        comment = "exact match"
    elif not expected and not actual:
        score = 1.0
        comment = "correctly used no tools"
    elif not expected and actual:
        score = 0.0
        comment = f"used {sorted(actual)} but should have used none"
    elif expected and not actual:
        score = 0.0
        comment = f"used no tools but should have used {sorted(expected)}"
    else:
        overlap = expected & actual
        union = expected | actual
        score = round(len(overlap) / len(union), 2)
        comment = f"expected={sorted(expected)}, got={sorted(actual)}"

    return Evaluation(name="tool_selection", value=score, comment=comment)


def eval_latency(output, **kwargs) -> Evaluation:
    return Evaluation(name="latency_sec", value=output.get("latency_sec", 0))


# ── Main ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    app = build_graph()

    print(f"🧪 Session-Aware Eval")
    print(f"   Model: {provider['model']}")
    print(f"{'=' * 60}\n")

    all_scores = []

    for conv in CONVERSATIONS:
        session_id = f"eval-{conv['name']}-{uuid.uuid4().hex[:8]}"
        print(f"📎 Session: {conv['name']} ({session_id})")
        print(f"   User: {conv['user_id']}")

        session_scores = []

        for i, turn in enumerate(conv["turns"], 1):
            start = time.time()
            result = run_agent(
                turn["input"], app,
                session_id=session_id,
                user_id=conv["user_id"],
            )
            latency = round(time.time() - start, 2)

            expected = set(turn["expected_tools"])
            actual = set(result.get("tools_used", []))
            match = expected == actual

            session_scores.append(1.0 if match else 0.0)
            all_scores.append(1.0 if match else 0.0)

            status = "✅" if match else "❌"
            print(f"   [{i}] {status} Q: {turn['input'][:50]}")
            print(f"       expected={sorted(expected)}, got={sorted(actual)}, {latency}s")

        accuracy = sum(session_scores) / len(session_scores)
        print(f"   → Session accuracy: {accuracy:.0%}\n")

    overall = sum(all_scores) / len(all_scores)
    print(f"{'=' * 60}")
    print(f"📊 Overall accuracy: {overall:.0%} ({int(sum(all_scores))}/{len(all_scores)} turns)")
    print(f"{'=' * 60}")

    lf.flush()
    print(f"\n✓ Check Langfuse UI:")
    print(f"  → Sessions → see eval sessions grouped by conversation")
    print(f"  → Each session has multiple traces (one per turn)")
