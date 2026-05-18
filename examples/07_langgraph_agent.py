"""
Example 7: LangGraph Agent with Tools + Langfuse Tracing
==========================================================
Learn: LangGraph ReAct agent, tool calling, Langfuse auto-tracing.

Architecture (simple — let the LLM route itself):
  User Query → LLM (all tools bound) ↔ Tool Execution → Final Answer

Run:  uv run python examples/07_langgraph_agent.py
"""

import math
import os
from pathlib import Path

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, END, MessagesState
from langgraph.prebuilt import ToolNode

from shared import get_provider, get_langfuse, load_config, _resolve

# ── Setup ────────────────────────────────────────────────────────────

provider = get_provider()
lf = get_langfuse()

# Set env vars for Langfuse CallbackHandler auto-discovery
cfg = load_config()
os.environ["LANGFUSE_PUBLIC_KEY"] = _resolve(cfg["langfuse"]["public_key"])
os.environ["LANGFUSE_SECRET_KEY"] = _resolve(cfg["langfuse"]["secret_key"])
os.environ["LANGFUSE_BASE_URL"] = cfg["langfuse"]["base_url"]

from langfuse.langchain import CallbackHandler
langfuse_handler = CallbackHandler()

SKILLS_DIR = Path(__file__).parent / "07_skills"
SYSTEM_PROMPT = (SKILLS_DIR / "system.md").read_text()


def get_llm(**kwargs):
    return ChatOpenAI(
        model=provider["model"],
        api_key=provider["api_key"],
        base_url=provider["base_url"],
        temperature=0,
        **kwargs,
    )


# ── Simulated MCP Tools ─────────────────────────────────────────────

@tool
def file_read(path: str) -> str:
    """Read contents of a file. Simulated MCP tool."""
    fake_files = {
        "config.yaml": "active_provider: lmstudio\nmodel: gemma-4-26b",
        "README.md": "# My Project\nA cool project that does things.",
        "main.py": "def main():\n    print('Hello world')\n\nif __name__ == '__main__':\n    main()",
        "data.json": '{"users": [{"name": "Alice", "age": 30}, {"name": "Bob", "age": 25}]}',
    }
    for key, content in fake_files.items():
        if key in path:
            return content
    return f"Error: File '{path}' not found."


@tool
def web_search(query: str) -> str:
    """Search the web for information. Simulated MCP tool."""
    fake_results = {
        "langgraph": "LangGraph is a framework for building stateful, multi-agent applications with LLMs.",
        "langfuse": "Langfuse is an open-source LLM engineering platform for tracing, evaluation, and prompt management.",
        "python": "Python is a high-level programming language. Latest version is 3.12.",
        "weather": "Today's weather: 72°F (22°C), partly cloudy.",
    }
    for key, result in fake_results.items():
        if key.lower() in query.lower():
            return f"Search results for '{query}':\n{result}"
    return f"Search results for '{query}':\nNo relevant results found."


@tool
def calculator(expression: str) -> str:
    """Evaluate a mathematical expression. Supports sqrt, pow, pi, e, abs, round, min, max."""
    allowed = {
        "abs": abs, "round": round, "min": min, "max": max,
        "sqrt": math.sqrt, "pow": pow, "pi": math.pi, "e": math.e,
    }
    try:
        result = eval(expression, {"__builtins__": {}}, allowed)
        return f"{expression} = {result}"
    except Exception as e:
        return f"Error evaluating '{expression}': {e}"


@tool
def run_code(code: str) -> str:
    """Execute Python code and return the output. Simulated MCP tool."""
    import re
    if "print" in code:
        match = re.search(r"print\((.+?)\)", code)
        if match:
            return f"Output: {match.group(1)}"
    if "def " in code:
        return "Function defined successfully."
    if "import" in code:
        return "Module imported successfully."
    return "Code executed successfully. No output."


ALL_TOOLS = [file_read, web_search, calculator, run_code]


# ── Build the Graph ──────────────────────────────────────────────────

def call_model(state: MessagesState):
    """LLM node: decides to use tools or answer directly."""
    llm = get_llm().bind_tools(ALL_TOOLS)
    messages = [SystemMessage(content=SYSTEM_PROMPT)] + state["messages"]
    response = llm.invoke(messages)

    if hasattr(response, "tool_calls") and response.tool_calls:
        tools = [tc["name"] for tc in response.tool_calls]
        print(f"  🔧 Tool calls: {tools}")
    else:
        print(f"  💬 Direct answer")

    return {"messages": [response]}


def should_continue(state: MessagesState) -> str:
    last = state["messages"][-1]
    if hasattr(last, "tool_calls") and last.tool_calls:
        return "tools"
    return END


def build_graph():
    graph = StateGraph(MessagesState)

    graph.add_node("agent", call_model)
    graph.add_node("tools", ToolNode(ALL_TOOLS))

    graph.set_entry_point("agent")
    graph.add_conditional_edges("agent", should_continue, ["tools", END])
    graph.add_edge("tools", "agent")  # loop back after tool execution

    return graph.compile()


# ── Run ──────────────────────────────────────────────────────────────

def run_agent(query: str, app=None) -> dict:
    if app is None:
        app = build_graph()

    result = app.invoke(
        {"messages": [HumanMessage(content=query)]},
        config={"callbacks": [langfuse_handler]},
    )

    final_msg = result["messages"][-1]

    tools_used = []
    for msg in result["messages"]:
        if hasattr(msg, "tool_calls") and msg.tool_calls:
            tools_used.extend([tc["name"] for tc in msg.tool_calls])

    return {
        "answer": final_msg.content if hasattr(final_msg, "content") else str(final_msg),
        "tools_used": tools_used,
        "message_count": len(result["messages"]),
    }


if __name__ == "__main__":
    app = build_graph()

    test_queries = [
        "Read the config.yaml file and tell me what model is configured",
        "Search for information about LangGraph",
        "What is 15 * 23 + 7?",
        "What is the meaning of life?",
        "Calculate the square root of 144 and then multiply by pi",
        "Find tutorials about Langfuse evaluation",
    ]

    print(f"🤖 LangGraph Agent (ReAct)")
    print(f"   Model: {provider['model']} @ {provider['base_url']}")
    print(f"   Tools: {[t.name for t in ALL_TOOLS]}")
    print()

    for query in test_queries:
        print(f"━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
        print(f"Q: {query}")
        result = run_agent(query, app)
        print(f"  Tools used: {result['tools_used'] or 'none'}")
        print(f"  A: {result['answer'][:200]}")
        print()

    lf.flush()
    print("✓ Check Langfuse UI → Traces to see agent ↔ tool loop!")
