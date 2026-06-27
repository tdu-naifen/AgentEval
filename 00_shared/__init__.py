"""00_shared — the AgentEval backbone, imported by every numbered folder.

Purpose: one place for the LLM facade (copilot), retrieval stack, MCP tool
server, synthetic corpus, eval golden set, and tracing — so each teaching
folder (01..07) is a thin demo on top of a shared, well-commented foundation.

Interview concept: this file solves a packaging wrinkle that maps to a real
lesson — *the boundary of a system needs a stable, named contract*. The repo's
folders are named `00_shared`, `01_rag_pipeline`, ... which are NOT valid Python
identifiers, so they cannot be imported as packages directly. We give the
backbone a clean, stable name (`shared`) regardless of the directory's digit
prefix.

Where it sits in Ingest -> Retrieve -> Reason -> Validate -> Surface -> Learn:
the backbone supplies the reusable pieces of *every* stage; the folders compose
them into stage-specific demos. (Maps to spec §3 Architecture.)

How the alias works
-------------------
A folder's `run.py` puts the repo root on `sys.path` and does:

    import importlib
    importlib.import_module("00_shared")   # runs THIS file once
    from shared.llm import ask, ask_json   # clean imports thereafter

The line below registers this already-imported package object under the name
`shared`, so `shared.llm`, `shared.retrieval.store`, etc. resolve normally
(including the modules' own relative imports). We use `setdefault` so we never
clobber a real top-level `shared` package if one ever exists.
"""

import sys as _sys

# WHY setdefault (not assignment): be a good citizen — only claim the `shared`
# name if nothing else already owns it. This keeps the shim invisible and safe.
_sys.modules.setdefault("shared", _sys.modules[__name__])
