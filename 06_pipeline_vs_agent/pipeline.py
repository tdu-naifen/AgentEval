"""pipeline.py — the SAME task solved as a FIXED, deterministic pipeline.

Purpose: answer the E1342 SRE question with Python orchestrating copilot in a
fixed sequence of stages — retrieve → synthesize → validate — with a known, small
number of LLM calls. This is the "default" architecture folder 06 measures the
agent against.

Interview concept (spec §4): *default to a pipeline.* When the steps are known in
advance (we always retrieve, then always synthesize, then always validate), hard-
coding that control flow in Python buys predictability and a fixed cost: the model
is invoked only where judgment is genuinely needed (synthesis), and never decides
*what to do next*. Retrieval is deterministic code, not a model choice.

Where it sits in the loop: a complete Ingest→Retrieve→Reason→Validate pass with
the control flow pinned by code (contrast agent.py, where the model owns the flow).

Maps to spec §4 (06 pipeline side), §3.3 (retrieval), §1 (01_rag_pipeline's fixed
pipeline pattern, here reduced to the single comparison task).
"""

from __future__ import annotations

from . import common
from .common import Answer, LLMMeter

# The synthesis output contract. Forcing structure here is the pipeline's Validate
# stage folded into generation (API.md §2 ask_json): we never parse free text, so a
# malformed answer fails loudly at the schema gate instead of silently downstream.
_ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "root_cause": {"type": "string"},
        "fix_steps": {"type": "array", "items": {"type": "string"}},
        "cited_doc_ids": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["root_cause", "fix_steps", "cited_doc_ids"],
}

# Fixed retrieval breadth. WHY a constant, not a model decision: in a pipeline the
# "how many docs do I pull" question is answered once, at design time, by the
# engineer — that is precisely the predictability the pipeline trades for.
_TOP_K = 3


def run_pipeline(index, meter: LLMMeter, trace=None) -> Answer:
    """Execute the three fixed stages and return a structured, cited Answer.

    The control flow is the teaching point: every run does EXACTLY these steps in
    EXACTLY this order, so the LLM-call count is constant (one synthesis call) and
    the behavior is reproducible. The model supplies judgment (synthesize a root
    cause from the retrieved evidence) but never supplies *control* (it cannot
    decide to retrieve again, or to stop early).

    Args:
        index: the shared prebuilt retriever (built once in common.build_index).
        meter: the per-run LLM-call/token meter (cost instrument).
        trace: optional Trace to narrate the stages into.

    Returns: an Answer; quality is graded by the caller via common.grade.

    Trade-off demonstrated (§7): a fixed call budget (=1) and deterministic
    retrieval give low latency, low cost, and high predictability — at the price of
    no adaptivity if the first retrieval were to miss.
    """
    # -- Stage 1: Retrieve (deterministic code, ZERO LLM calls) ----------------
    # Hybrid fusion means the rare code E1342 (BM25's strength) surfaces the right
    # runbook without any model round-trip — retrieval is a function, not a choice.
    hits = index.hybrid.search(common.TASK_QUERY, k=_TOP_K)
    retrieved_ids = [h.doc_id for h in hits]
    if trace is not None:
        trace.log_step("retrieval", ids=retrieved_ids, method="hybrid", k=_TOP_K, llm_calls=0)

    # Expand the retrieved ids to compact context. Bounded by render_doc so the
    # synthesis prompt's token cost can't balloon with document length (§7).
    context = "\n\n".join(common.render_doc(index.by_id[i]) for i in retrieved_ids if i in index.by_id)

    # -- Stage 2: Synthesize (the ONE LLM call — judgment, not control) ---------
    prompt = (
        "You are an SRE assistant. Using ONLY the runbook context below, answer the question.\n"
        f"Question: {common.TASK_QUERY}\n\n"
        f"Context:\n{context}\n\n"
        "Give the root cause, the concrete fix steps, and cite the doc ids you used "
        "(cited_doc_ids must be a subset of the ids shown in brackets above)."
    )
    raw = meter.ask_json(prompt, _ANSWER_SCHEMA)
    if trace is not None:
        trace.log_step("prompt", stage="synthesis", llm_calls=1, cited=raw.get("cited_doc_ids", []))

    answer = Answer(
        root_cause=raw.get("root_cause", ""),
        fix_steps=list(raw.get("fix_steps", [])),
        cited_doc_ids=list(raw.get("cited_doc_ids", [])),
    )

    # -- Stage 3: Validate (cheap, deterministic grounding gate, ZERO LLM calls) -
    # Drop any citation the model invented that wasn't actually retrieved. This is
    # the pipeline's structural safety net: grounding is enforced by code, so a
    # hallucinated source can't reach the user. Done WITHOUT a model call.
    grounded = [i for i in answer.cited_doc_ids if i in retrieved_ids]
    answer.cited_doc_ids = grounded or retrieved_ids  # fall back to what we showed
    if trace is not None:
        trace.log_step("validation", grounded_citations=answer.cited_doc_ids, llm_calls=0)

    return answer
