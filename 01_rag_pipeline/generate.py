"""generate.py — the Reason + Validate stages: answer from context, then gate it.

Purpose: close the pipeline. Take the retrieved context, ask copilot (via the
`shared.llm.ask` facade) to answer the query grounded in that context and cite a
doc id, then run a deterministic VALIDATION GATE on the answer — it must be
non-empty and cite a doc id that actually appears in the retrieved set. The gate
is a pure function (no LLM), so it is testable on its own and runs even when the
generation call is skipped.

Interview concept: *generation and validation are separate stages — never trust
raw model text.* Reason produces a candidate; Validate decides whether to trust
it. Requiring a citation grounded in retrieved docs is the cheapest useful gate:
it catches the model answering from parametric memory (ungrounded) or citing a
doc we never retrieved (hallucinated provenance). This is the Validate rung of
the loop and the seam folder 05 later extends into a full ladder.

Where it sits in the loop: Reason (`ask`) → Validate (`validate_answer`). We keep
copilot calls to a couple of representative queries (budget/latency, spec §7) and
degrade gracefully: if the LLM call fails, the gate still demonstrates on a stub.

Maps to spec §4 (01_rag_pipeline generation + validation gate) and §5/§6
(validation as a gate; structured/format checks close to the source).
"""

from __future__ import annotations

import re

# Allow BOTH `uv run python 01_rag_pipeline/generate.py` (gate self-test) and
# `import generate` from run.py. Bootstrap the `shared` alias when run directly so
# the absolute import below resolves; no-op when run.py already registered it.
if __package__ in (None, ""):
    import importlib
    import pathlib
    import sys

    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
    importlib.import_module("00_shared")

from shared.llm import ask

from metrics import ranked_doc_ids

# A citation looks like [doc_id]. WHY square brackets: an unambiguous, machine-
# checkable token the model can emit inline, so the gate is a cheap regex, not an
# LLM judge. The id charset matches our corpus ids (snake_case + digits).
_CITATION_RE = re.compile(r"\[([a-z0-9_]+)\]")


def build_prompt(query: str, context_hits: list, *, max_chunks: int = 4) -> tuple[str, list[str]]:
    """Assemble a grounded prompt from the top retrieved chunks.

    Returns (prompt, allowed_doc_ids). We number each context block with its doc
    id and instruct the model to answer ONLY from the context and cite the doc id
    it used in [brackets]. WHY include the ids in-context: the citation gate can
    only pass if the model echoes a real retrieved id, so the prompt must show it
    the exact ids it is allowed to cite — grounding and validation are co-designed.
    """
    allowed: list[str] = []
    blocks: list[str] = []
    for h in context_hits[:max_chunks]:
        if h.doc_id not in allowed:
            allowed.append(h.doc_id)
        # Trim each chunk so the prompt stays small (token cost) but keeps signal.
        snippet = h.text.strip().replace("\n", " ")
        blocks.append(f"[{h.doc_id}] {snippet[:500]}")
    context = "\n\n".join(blocks)
    prompt = (
        "You are an SRE assistant. Answer the question using ONLY the context "
        "below. Be concise (2-3 sentences). You MUST cite the doc id you used in "
        "square brackets, e.g. [cpu_saturation_runbook]. If the context does not "
        "contain the answer, say so and cite the closest doc.\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {query}\n\nAnswer (with a [doc_id] citation):"
    )
    return prompt, allowed


def validate_answer(answer: str, allowed_doc_ids: list[str]) -> dict:
    """The validation GATE: a pure, deterministic format/grounding check.

    Rules (cheapest-first, the §5 ladder's bottom rung):
      1. answer is non-empty,
      2. it contains at least one [doc_id] citation,
      3. every cited id is one we actually retrieved (grounded provenance).

    Returns a verdict dict {passed, reason, citations} — structured so a trace can
    record exactly why the gate passed or failed. WHY pure (no LLM): a gate you
    can't run deterministically isn't a gate; this one is reproducible and free,
    so it belongs right next to generation. Semantic faithfulness (does the answer
    actually follow from the doc?) is a costlier rung left to folders 03/05.
    """
    if not answer or not answer.strip():
        return {"passed": False, "reason": "empty answer", "citations": []}
    cited = _CITATION_RE.findall(answer)
    if not cited:
        return {"passed": False, "reason": "no [doc_id] citation present", "citations": []}
    allowed = set(allowed_doc_ids)
    ungrounded = [c for c in cited if c not in allowed]
    if ungrounded:
        # Citing a doc we never retrieved = fabricated provenance. Hard fail: this
        # is precisely the failure the gate exists to catch.
        return {
            "passed": False,
            "reason": f"cited id(s) not in retrieved context: {ungrounded}",
            "citations": cited,
        }
    return {"passed": True, "reason": "cites a retrieved doc id", "citations": cited}


def generate_and_validate(query: str, retriever, *, k: int = 4, trace=None) -> dict:
    """Run Reason (ask) → Validate (gate) for one query, tracing each stage.

    Retrieves with hybrid (the production default), builds a grounded prompt,
    calls copilot once, then gates the answer. WHY wrapped in try/except: copilot
    is a network call with cost/latency risk (spec §6/§7); if it fails we degrade
    to a DEGRADED verdict rather than crashing the demo — the retrieval/eval parts
    of the pipeline never depend on the LLM. Returns a result dict for run.py.
    """
    hits = retriever.search(query, k=k)
    prompt, allowed = build_prompt(query, hits)
    if trace is not None:
        # Record the context we grounded on — the provenance an auditor needs.
        trace.log_step("retrieval", query=query, method="hybrid", k=k,
                       ids=ranked_doc_ids(hits))
        trace.log_step("prompt", chars=len(prompt), allowed_ids=allowed)

    try:
        # `or ""` guards the rare non-raising failure (a transport returning
        # empty/None) so the gate still runs and slicing below can't TypeError.
        answer = ask(prompt) or ""
        # An empty answer is a generation failure too, even without an exception —
        # mark it degraded so it reads as "no LLM", not a content FAIL.
        degraded = not answer.strip()
    except Exception as e:  # CopilotError/ACPError/timeout — keep the demo alive
        answer = ""
        degraded = True
        if trace is not None:
            trace.log_step("error", stage="generation", message=str(e)[:200])

    verdict = validate_answer(answer, allowed)
    if trace is not None:
        trace.log_step("output", answer=answer[:400], degraded=degraded)
        trace.log_step("validation", passed=verdict["passed"], reason=verdict["reason"],
                       citations=verdict["citations"], rung="schema/format")

    return {"query": query, "answer": answer, "allowed": allowed,
            "verdict": verdict, "degraded": degraded}


if __name__ == "__main__":
    # Self-test of the GATE only (pure, no copilot) so it's verifiable offline.
    # Run: uv run python 01_rag_pipeline/generate.py
    allowed = ["cpu_saturation_runbook", "alert_high_cpu"]
    good = "Profile hot threads and shed load [cpu_saturation_runbook]."
    no_cite = "Profile hot threads and shed load."
    bad_cite = "Buy a better cooler [cpu_cooler_buying_guide]."
    for label, ans in [("grounded", good), ("no-citation", no_cite), ("ungrounded", bad_cite)]:
        v = validate_answer(ans, allowed)
        print(f"  [{label:11s}] passed={v['passed']}  reason={v['reason']}")
    assert validate_answer(good, allowed)["passed"]
    assert not validate_answer(no_cite, allowed)["passed"]
    assert not validate_answer(bad_cite, allowed)["passed"]
    print("validation-gate self-test OK")
