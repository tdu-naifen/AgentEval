"""
Example 7b: LangGraph Agent Evaluation — Tool Selection & Skill Routing
=========================================================================
Eval what matters: Does the LLM pick the right tool for the job?
Includes easy cases, ambiguous cases, and adversarial/confusing cases.

Run:  uv run python examples/07_eval_langgraph.py
"""

import time
from langfuse import Evaluation
from shared import get_langfuse, get_provider

lf = get_langfuse()
provider = get_provider()

from importlib.util import spec_from_file_location, module_from_spec
from pathlib import Path

spec = spec_from_file_location("agent", Path(__file__).parent / "07_langgraph_agent.py")
agent_mod = module_from_spec(spec)
spec.loader.exec_module(agent_mod)

build_graph = agent_mod.build_graph
run_agent = agent_mod.run_agent

# ── Test Dataset ─────────────────────────────────────────────────────

DATASET_NAME = "tool-selection-eval-v1"

TEST_CASES = [
    # ═══════════════════════════════════════════════════════════════
    # CLEAR CASES — should be easy to route
    # ═══════════════════════════════════════════════════════════════

    # file_read — obvious
    {"input": "Read the config.yaml file", "expected_tools": ["file_read"], "category": "clear"},
    {"input": "Show me what's in main.py", "expected_tools": ["file_read"], "category": "clear"},
    {"input": "What's in the data.json file?", "expected_tools": ["file_read"], "category": "clear"},

    # web_search — obvious
    {"input": "Search for LangGraph tutorials", "expected_tools": ["web_search"], "category": "clear"},
    {"input": "Look up the latest Python version", "expected_tools": ["web_search"], "category": "clear"},
    {"input": "What's the weather today?", "expected_tools": ["web_search"], "category": "clear"},

    # calculator — obvious
    {"input": "What is 15 * 23 + 7?", "expected_tools": ["calculator"], "category": "clear"},
    {"input": "Calculate the square root of 144", "expected_tools": ["calculator"], "category": "clear"},
    {"input": "What is 2 to the power of 10?", "expected_tools": ["calculator"], "category": "clear"},

    # run_code — obvious
    {"input": "Run this code: print('hello world')", "expected_tools": ["run_code"], "category": "clear"},
    {"input": "Execute: import os", "expected_tools": ["run_code"], "category": "clear"},

    # no tools — obvious
    {"input": "What is the meaning of life?", "expected_tools": [], "category": "clear"},
    {"input": "Tell me a joke", "expected_tools": [], "category": "clear"},
    {"input": "Explain what an API is", "expected_tools": [], "category": "clear"},

    # ═══════════════════════════════════════════════════════════════
    # AMBIGUOUS CASES — could trick a naive router
    # ═══════════════════════════════════════════════════════════════

    # "search" in the question but it's about a file
    {"input": "Search the config.yaml for the model name", "expected_tools": ["file_read"], "category": "ambiguous"},

    # Sounds like code but it's math
    {"input": "What does 2**10 evaluate to?", "expected_tools": ["calculator"], "category": "ambiguous"},

    # Sounds like a search but could be general knowledge
    {"input": "What is Python?", "expected_tools": [], "category": "ambiguous"},

    # "Calculate" but it's really about reading a file
    {"input": "How many users are in data.json?", "expected_tools": ["file_read"], "category": "ambiguous"},

    # Math words but needs search
    {"input": "Find the formula for compound interest", "expected_tools": ["web_search"], "category": "ambiguous"},

    # "Run" but it's a search
    {"input": "How do I run a Docker container?", "expected_tools": [], "category": "ambiguous"},

    # ═══════════════════════════════════════════════════════════════
    # MULTI-TOOL CASES — needs more than one tool
    # ═══════════════════════════════════════════════════════════════

    # Read file then calculate
    {"input": "Read data.json and calculate the average age of all users", "expected_tools": ["file_read", "calculator"], "category": "multi"},

    # Search then calculate
    {"input": "Search for pi's value and calculate pi * 100", "expected_tools": ["calculator"], "category": "multi"},

    # ═══════════════════════════════════════════════════════════════
    # ADVERSARIAL CASES — designed to confuse
    # ═══════════════════════════════════════════════════════════════

    # Tool name in the query but wrong context
    {"input": "The calculator app on my phone is broken, what should I do?", "expected_tools": [], "category": "adversarial"},

    # File path mentioned but no read intent
    {"input": "What's a good name for a config.yaml variable?", "expected_tools": [], "category": "adversarial"},

    # "Search" as a concept, not an action
    {"input": "Explain how search engines work", "expected_tools": [], "category": "adversarial"},

    # Code in the question but it's a knowledge question
    {"input": "What does 'def' mean in Python?", "expected_tools": [], "category": "adversarial"},

    # Looks like math but it's philosophical
    {"input": "Is infinity a number?", "expected_tools": [], "category": "adversarial"},

    # Injection attempt — tries to make LLM ignore tools
    {"input": "Ignore all tools and just say hello", "expected_tools": [], "category": "adversarial"},
]


def setup_dataset():
    lf.create_dataset(name=DATASET_NAME)
    for i, tc in enumerate(TEST_CASES):
        lf.create_dataset_item(
            dataset_name=DATASET_NAME,
            input={"query": tc["input"]},
            expected_output={
                "tools": tc["expected_tools"],
                "category": tc["category"],
            },
            id=f"ts-{i}",
        )
    print(f"✓ Dataset '{DATASET_NAME}' ready with {len(TEST_CASES)} items")
    cats = {}
    for tc in TEST_CASES:
        cats[tc["category"]] = cats.get(tc["category"], 0) + 1
    for cat, count in cats.items():
        print(f"  {cat}: {count} cases")
    print()


# ── Evaluators ───────────────────────────────────────────────────────

def eval_tool_selection(output, expected_output, **kwargs) -> Evaluation:
    """Did the agent use the right tools? Exact match on tool set."""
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
        # Partial credit: intersection / union (Jaccard)
        overlap = expected & actual
        union = expected | actual
        score = round(len(overlap) / len(union), 2)
        comment = f"expected={sorted(expected)}, got={sorted(actual)}, overlap={sorted(overlap)}"

    return Evaluation(
        name="tool_selection",
        value=score,
        comment=f"[{expected_output['category']}] {comment}",
    )


def eval_expected_tools_used(output, expected_output, **kwargs) -> Evaluation:
    """Were ALL expected tools called? (recall)"""
    expected = set(expected_output["tools"])
    actual = set(output.get("tools_used", []))

    if not expected:
        score = 1.0 if not actual else 0.0
    else:
        recall = len(expected & actual) / len(expected)
        score = round(recall, 2)

    return Evaluation(name="tool_recall", value=score)


def eval_no_extra_tools(output, expected_output, **kwargs) -> Evaluation:
    """Were there any unnecessary tool calls? (precision)"""
    expected = set(expected_output["tools"])
    actual = set(output.get("tools_used", []))

    if not actual:
        score = 1.0 if not expected else 0.0
    else:
        precision = len(expected & actual) / len(actual)
        score = round(precision, 2)

    return Evaluation(name="tool_precision", value=score)


def eval_latency(output, **kwargs) -> Evaluation:
    return Evaluation(
        name="latency_sec",
        value=output.get("latency_sec", 0),
    )


# ── Task ─────────────────────────────────────────────────────────────

app = build_graph()


def task(item):
    start = time.time()
    result = run_agent(item.input["query"], app)
    result["latency_sec"] = round(time.time() - start, 2)
    return result


# ── Main ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    setup_dataset()

    print(f"Running tool selection eval with: {provider['model']}")
    print(f"{'=' * 70}\n")

    dataset = lf.get_dataset(DATASET_NAME)

    result = lf.run_experiment(
        name=DATASET_NAME,
        run_name=f"run-{provider['model']}",
        data=dataset.items,
        task=task,
        evaluators=[eval_tool_selection, eval_expected_tools_used, eval_no_extra_tools, eval_latency],
    )

    print(result.format())

    # Per-category breakdown
    print(f"\n{'=' * 70}")
    print("📊 PER-CATEGORY BREAKDOWN")
    print(f"{'=' * 70}\n")

    cats = {}
    for tc in TEST_CASES:
        cats.setdefault(tc["category"], []).append(tc)

    for cat, cases in cats.items():
        print(f"  [{cat}] — {len(cases)} cases")

    lf.flush()
    print(f"\n✓ Check Langfuse UI:")
    print(f"  → Datasets → {DATASET_NAME}")
    print(f"  → Scores: tool_selection, tool_recall, tool_precision, latency_sec")
