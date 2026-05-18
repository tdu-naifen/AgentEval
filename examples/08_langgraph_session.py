"""
Example 8: LangGraph Agent with Sessions + Langfuse Tracing
=============================================================
Learn: Langfuse sessions — group multi-turn conversations under one session_id.

Same agent as Example 7, but now we simulate a multi-turn chat where all turns
belong to the same session. Langfuse UI → Sessions shows the full conversation.

Run:  uv run python examples/08_langgraph_session.py
"""

import math
import os
import uuid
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

SKILLS_DIR = Path(__file__).parent / "08_skills"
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
    graph.add_edge("tools", "agent")

    return graph.compile()


# ── Run with Session ─────────────────────────────────────────────────

def run_agent(query: str, app=None, session_id: str = None, user_id: str = None) -> dict:
    """Run agent with optional session_id to group traces in Langfuse.

    Uses config.metadata with langfuse_session_id / langfuse_user_id
    as recommended by Langfuse docs for LangChain/LangGraph integration.
    """
    if app is None:
        app = build_graph()

    handler = CallbackHandler()

    # Pass session/user via metadata — Langfuse picks these up automatically
    metadata = {}
    if session_id:
        metadata["langfuse_session_id"] = session_id
    if user_id:
        metadata["langfuse_user_id"] = user_id

    result = app.invoke(
        {"messages": [HumanMessage(content=query)]},
        config={"callbacks": [handler], "metadata": metadata},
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


# ── Main: Simulate Multi-Turn Conversations ─────────────────────────

if __name__ == "__main__":
    app = build_graph()

    # ── Conversation 1: A developer debugging a project ──────────
    session_1 = f"dev-session-{uuid.uuid4().hex[:8]}"
    user_1 = "developer-alice"

    conv1 = [
        "Read the config.yaml file",
        "What model is configured there?",
        "Search for information about that model",
        "Calculate 26 billion parameters divided by 4 billion activated",
    ]

    print(f"🤖 LangGraph Agent with Sessions")
    print(f"   Model: {provider['model']} @ {provider['base_url']}")
    print(f"   Tools: {[t.name for t in ALL_TOOLS]}")
    print()

    print(f"{'=' * 60}")
    print(f"📎 Session 1: Developer debugging")
    print(f"   session_id: {session_1}")
    print(f"   user_id:    {user_1}")
    print(f"{'=' * 60}")

    for i, query in enumerate(conv1, 1):
        print(f"\n[Turn {i}] Q: {query}")
        result = run_agent(query, app, session_id=session_1, user_id=user_1)
        print(f"  Tools: {result['tools_used'] or 'none'}")
        print(f"  A: {result['answer'][:150]}")

    # ── Conversation 2: A student doing homework ─────────────────
    session_2 = f"hw-session-{uuid.uuid4().hex[:8]}"
    user_2 = "student-bob"

    conv2 = [
        "What is the meaning of life?",
        "Calculate the square root of 144",
        "Now multiply that by pi",
        "Search for the history of pi",
        "Run this code: print('pi is approximately 3.14159')",
    ]

    print(f"\n\n{'=' * 60}")
    print(f"📎 Session 2: Student homework")
    print(f"   session_id: {session_2}")
    print(f"   user_id:    {user_2}")
    print(f"{'=' * 60}")

    for i, query in enumerate(conv2, 1):
        print(f"\n[Turn {i}] Q: {query}")
        result = run_agent(query, app, session_id=session_2, user_id=user_2)
        print(f"  Tools: {result['tools_used'] or 'none'}")
        print(f"  A: {result['answer'][:150]}")

    # ── Conversation 3: Single-turn queries (no session) ─────────
    print(f"\n\n{'=' * 60}")
    print(f"📎 No session: One-off queries")
    print(f"{'=' * 60}")

    oneoffs = [
        "What's the weather today?",
        "Read main.py",
    ]

    for query in oneoffs:
        print(f"\nQ: {query}")
        result = run_agent(query, app)  # no session_id
        print(f"  Tools: {result['tools_used'] or 'none'}")
        print(f"  A: {result['answer'][:150]}")

    lf.flush()

    print(f"\n{'=' * 60}")
    print(f"✓ Check Langfuse UI:")
    print(f"  → Sessions → see {session_1} and {session_2}")
    print(f"  → Each session groups its multi-turn traces together")
    print(f"  → One-off queries appear as standalone traces (no session)")
    print(f"{'=' * 60}")
