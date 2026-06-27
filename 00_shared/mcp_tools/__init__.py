"""mcp_tools — a Python MCP server exposing the corpus + action tools.

`tools.py` holds the framework-free logic (retrieval + action ledger + guardrails)
and is directly unit-testable; `server.py` is the thin FastMCP stdio wrapper
copilot connects to. The agent folders (02, 04, 06) drive these tools and observe
the loop. See spec §3.2 and 00_shared/API.md for how copilot is pointed at it.
"""
