"""search_session.py — the search TOOLS + guardrails, framework-free (the tool layer).

Purpose: the concrete logic behind the three tools the autonomous agent drives —
`expand(node)`, `inspect(node)`, `mark_done(node)` — written as plain Python so
it is unit-testable WITHOUT an MCP server and reusable by BOTH integration paths
(the in-process observed loop in `agent.py` AND the copilot-side MCP server in
`search_mcp_server.py`). One `SearchSession` owns the graph, the discovered
frontier, the budget, and the terminal flag — exactly the stateful surface an
agent loop needs.

Interview concept: *the tool layer is where agent guardrails actually live*
(spec §3.2), applied here to a bounded SEARCH. The session enforces what makes
autonomy safe and the loop provably halting: a step+token BUDGET (`inspect`
charges tokens; over-budget reads are refused), an explicit TERMINAL predicate
(`mark_done` is verified by the harness, never taken on the model's word), and a
"must inspect before you can certify" rule (you cannot claim a root cause you
never read). These hold no matter how the model behaves.

Where it sits in the loop: Retrieve (`expand` reveals neighbors) + Reason/Act
(`inspect` reads + scores) + the Validate/terminate boundary (`mark_done`).

Maps to spec §4 (terminal predicate + budget; expand/inspect/mark_done tools) and
§3.2 (guardrails in the tool layer). Mirrors the backbone tools.py/server.py
split: logic here, MCP transport in search_mcp_server.py.
"""

from __future__ import annotations

from dataclasses import dataclass, field

# Allow direct execution for the __main__ self-test AND import from sibling
# modules. Both enter with no parent package; register `shared` once (idempotent).
if __package__ in (None, ""):
    import importlib
    import pathlib
    import sys

    _ROOT = pathlib.Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(_ROOT))            # repo root → `00_shared`/`shared`
    sys.path.insert(0, str(_ROOT / "04_autonomous_search_agent"))  # this folder
    importlib.import_module("00_shared")

from shared.mcp_tools.tools import CorpusTools
from shared.retrieval.chunk import count_tokens

from search_space import Goal, KnownNode, SearchGraph, SearchState, is_terminal


@dataclass
class Budget:
    """The provable-halting guarantee: a step cap AND a token cap.

    Two dimensions on purpose. `max_steps` bounds *how many decisions* the agent
    makes (it cannot loop forever); `max_tokens` bounds *how much it reads* (a few
    expensive `inspect`s can end a run even within the step cap) — the concrete
    cost ceiling an interviewer asks about. Either being hit halts the loop; that
    is what makes autonomy safe to switch on.
    """

    max_steps: int = 7
    max_tokens: int = 6000
    used_steps: int = 0
    used_tokens: int = 0

    def step_exhausted(self) -> bool:
        """True once the step budget is spent (checked by the loop each turn)."""
        return self.used_steps >= self.max_steps

    def token_exhausted(self) -> bool:
        """True once the token budget is spent (checked by the loop and by inspect)."""
        return self.used_tokens >= self.max_tokens

    def exhausted(self) -> bool:
        """True once either dimension is spent — the loop's hard stop."""
        return self.step_exhausted() or self.token_exhausted()

    def status(self) -> str:
        """Compact 'step 3/7 · tokens 850/6000' line for prompts and narration."""
        return (f"step {self.used_steps}/{self.max_steps} · "
                f"tokens {self.used_tokens}/{self.max_tokens}")


@dataclass
class ToolResult:
    """Uniform envelope every search tool returns: status + message + payload.

    A single shape keeps the agent loop and the trace easy to read (same idea as
    the backbone `CorpusTools` envelope): `ok` is the machine flag, `message` is
    the human/agent-facing explanation (critical on a refusal so the model can
    correct course), and `data` carries the tool-specific payload.
    """

    ok: bool
    message: str = ""
    data: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {"ok": self.ok, "message": self.message, **self.data}


class SearchSession:
    """One autonomous search over the corpus-graph, with all guardrails enforced.

    Why a class: the search is stateful — a frontier that grows, a budget that
    depletes, a best-so-far that improves, and a terminal flag that latches.
    Bundling that in one object makes the observed loop trivial to write and the
    MCP server a thin wrapper (the tools just delegate here). Construct, `seed()`
    the start symptom, then call `expand`/`inspect`/`mark_done`.

    Guardrails enforced here (spec §3.2):
      - Budget: every searching action charges one STEP and is refused once the
        step cap is spent; `inspect` additionally charges TOKENS and is refused
        once the token cap is hit. Charged in the tool layer so BOTH the in-process
        loop and a copilot-side loop are bounded identically — the loop provably
        halts no matter who drives.
      - Terminal predicate: `mark_done` is verified against `is_terminal` — a
        false claim is refused, so the model cannot fake success.
      - Inspect-before-done: you cannot `mark_done` a node you never `inspect`ed
        (the Root-Cause constraint is a fact about the body) — forces the cost.
    """

    def __init__(self, start_id: str, goal: Goal, budget: Budget,
                 graph: SearchGraph | None = None) -> None:
        self.graph = graph or SearchGraph()
        self.goal = goal
        self.budget = budget
        self.state = SearchState(start_id=start_id, goal=goal)
        # Backbone tools provide the REAL document read + terminal signal, and a
        # defense-in-depth call backstop set just above our step budget: our
        # step/token caps should fire first, but if a bug let the loop run on, the
        # backbone still raises BudgetError (layered guardrails, spec §3.2).
        self.tools = CorpusTools(max_calls=budget.max_steps + 3)
        self._seed(start_id)

    def _seed(self, start_id: str) -> None:
        """Seed the frontier with ONLY the symptom, un-expanded.

        WHY un-expanded: step 1 then forces the agent to `expand` the symptom to
        discover candidates, so a run shows the full expand→inspect→mark_done
        progression rather than starting omnisciently. The symptom (an alert) is
        never itself the goal (a postmortem).
        """
        doc = self.graph.node(start_id)
        if doc is None:
            raise ValueError(f"unknown start node {start_id!r}")
        self.state.known[start_id] = KnownNode(id=doc.id, title=doc.title, type=doc.type)

    def _begin_step(self) -> str | None:
        """Charge one step against the budget; refuse if the step cap is already spent.

        WHY in the tool layer (not the driving loop): the step budget is a safety
        property of the SYSTEM, so it must hold no matter who drives — our
        in-process loop OR copilot calling the MCP tools directly. Charging here
        means a copilot-side loop is bounded by the SAME cap as the observed loop;
        once spent, every searching action refuses, so the loop provably halts.
        Returns a refusal message when exhausted, else None (and consumes a step).
        """
        if self.budget.step_exhausted():
            return (f"step budget exhausted ({self.budget.status()}); no more actions. "
                    f"Stop, or mark_done your best inspected node if it satisfies the goal.")
        self.budget.used_steps += 1
        return None

    # -- the three tools the agent drives --------------------------------------

    def expand(self, node_id: str) -> dict:
        """Reveal a discovered node's neighbors, adding them to the frontier.

        The CHEAP move: it grows what the agent knows without reading any body
        (neighbor title/type come from frontmatter, disclosure-L1 cost). It is how
        the search advances through the state space toward the goal region.
        Charges one step; rejected if `node_id` is not yet discovered; a no-op if
        already expanded.
        """
        refusal = self._begin_step()
        if refusal:
            return ToolResult(False, refusal).as_dict()
        if node_id not in self.state.known:
            return ToolResult(False, f"{node_id!r} is not a discovered node; "
                              f"expand one already on your frontier.").as_dict()
        kn = self.state.known[node_id]
        if kn.expanded:
            return ToolResult(True, f"no-op: {node_id} already expanded; choose an "
                              f"un-expanded or un-inspected node.",
                              {"revealed": []}).as_dict()
        kn.expanded = True
        revealed: list[str] = []
        for nbr in self.graph.neighbors(node_id):
            if nbr not in self.state.known:
                doc = self.graph.node(nbr)
                if doc is None:
                    continue
                self.state.known[nbr] = KnownNode(id=doc.id, title=doc.title, type=doc.type)
                revealed.append(f"{doc.id}[{doc.type}]")
        return ToolResult(True, f"expanded {node_id}: revealed {len(revealed)} new node(s): "
                          f"{', '.join(revealed) if revealed else '(none new)'}",
                          {"revealed": revealed}).as_dict()

    def inspect(self, node_id: str) -> dict:
        """Read the full body, charge the token budget, and TEST the predicate.

        The EXPENSIVE move and the one that spends the token budget. It goes
        through the real backbone tool `CorpusTools.get_doc` (disclosure L3) and
        then applies `is_terminal`, so the agent learns exactly which constraints
        a node meets — the feedback it needs to home in or recognise a dead end.
        Refused once the token budget is exhausted (the cost ceiling in action).
        """
        refusal = self._begin_step()
        if refusal:
            return ToolResult(False, refusal).as_dict()
        if node_id not in self.state.known:
            return ToolResult(False, f"{node_id!r} is not a discovered node; "
                              f"inspect one on your frontier.").as_dict()
        if self.budget.token_exhausted():
            # The cost ceiling: no more expensive reads once the budget is spent.
            return ToolResult(False, f"token budget exhausted ({self.budget.status()}); "
                              f"cannot inspect. Call mark_done with your best node or stop.").as_dict()
        doc = self.graph.node(node_id)
        if doc is None:
            return ToolResult(False, f"{node_id!r} has no document.").as_dict()
        body = self.tools.get_doc(node_id).get("body", "")  # real backbone read
        tokens = count_tokens(body)
        self.budget.used_tokens += tokens
        verdict = is_terminal(doc, self.goal)
        kn = self.state.known[node_id]
        kn.inspected = True
        kn.score = verdict.score
        self.state.consider_best(kn)  # track best near-miss for budget-exhaustion report
        tail = ("→ ALL constraints satisfied; call mark_done on this node."
                if verdict.terminal else "→ not the goal yet.")
        return ToolResult(True, f"inspected {node_id} (+{tokens} tok): {verdict.reasons()} {tail}",
                          {"tokens": tokens, "constraints": verdict.constraints,
                           "terminal": verdict.terminal}).as_dict()

    def mark_done(self, node_id: str) -> dict:
        """Terminal action: the agent claims a node is the goal; the HARNESS verifies it.

        The crucial guardrail: success is decided by `is_terminal`, not by the
        model saying so. Two checks must pass: (1) the node was actually
        `inspect`ed — you cannot certify a root cause you never read, which also
        forces the agent to pay the token cost; and (2) the predicate holds. A
        correct claim latches `goal_node` via the backbone `mark_done` tool (so
        the terminal signal is recorded the standard way); a false claim is
        refused with the per-constraint reason. The termination analogue of the
        action whitelist.
        """
        refusal = self._begin_step()
        if refusal:
            return ToolResult(False, refusal).as_dict()
        if node_id not in self.state.known:
            return ToolResult(False, f"{node_id!r} is not a discovered node.").as_dict()
        doc = self.graph.node(node_id)
        if doc is None:
            return ToolResult(False, f"{node_id!r} has no document.").as_dict()
        if not self.state.known[node_id].inspected:
            return ToolResult(False, f"mark_done({node_id}) REFUSED: inspect a node before "
                              f"claiming it (the Root-Cause constraint is about its body).").as_dict()
        verdict = is_terminal(doc, self.goal)
        if not verdict.terminal:
            return ToolResult(False, f"mark_done({node_id}) REFUSED: predicate NOT satisfied "
                              f"({verdict.reasons()}). Keep searching.").as_dict()
        self.tools.mark_done({"goal_node": node_id})  # backbone terminal tool records the stop
        self.state.goal_node = node_id
        return ToolResult(True, f"mark_done({node_id}) ACCEPTED: terminal predicate satisfied. "
                          f"Goal reached.", {"goal_node": node_id}).as_dict()

    # -- views / introspection -------------------------------------------------

    def is_done(self) -> bool:
        """True once a node has been confirmed as the goal (the terminal predicate)."""
        return self.state.goal_node is not None

    def frontier_rows(self) -> list[KnownNode]:
        """Discovered nodes not yet confirmed as the goal — what the agent picks from."""
        return sorted(self.state.frontier(), key=lambda n: (n.inspected, n.id))


def dispatch(session: SearchSession, action: str, target: str) -> str:
    """Apply one validated action to a session and return its result message.

    Shared by both integration paths so 'the agent's action → tool result' mapping
    is identical whether the loop is driven in-process or by copilot. Returns the
    envelope's human-readable `message` (what the next prompt/trace shows).
    """
    if action == "expand":
        return session.expand(target)["message"]
    if action == "inspect":
        return session.inspect(target)["message"]
    if action == "mark_done":
        return session.mark_done(target)["message"]
    return f"unknown action {action!r}."  # unreachable when the action schema is enforced


if __name__ == "__main__":
    # Self-test: drive a session by hand and prove each guardrail fires. No model,
    # no MCP. Run: uv run python 04_autonomous_search_agent/search_session.py
    s = SearchSession("alert_high_cpu", Goal(domain="cpu"), Budget(max_steps=7))
    print("[search_session] seeded frontier:", [n.id for n in s.frontier_rows()])

    print("\n== expand the symptom ==")
    print("  ", s.expand("alert_high_cpu")["message"])

    print("\n== mark_done BEFORE inspect (must be refused) ==")
    r = s.mark_done("postmortem_cpu_runaway")
    print("  ok =", r["ok"], "->", r["message"])
    assert r["ok"] is False

    print("\n== inspect the postmortem (charges tokens, tests predicate) ==")
    r = s.inspect("postmortem_cpu_runaway")
    print("  ", r["message"], "| budget:", s.budget.status())

    print("\n== mark_done AFTER inspect (predicate holds → accepted) ==")
    r = s.mark_done("postmortem_cpu_runaway")
    print("  ok =", r["ok"], "->", r["message"])
    assert r["ok"] and s.is_done()

    print("\n== token-budget guardrail (tiny cap refuses the read) ==")
    tb = SearchSession("alert_high_cpu", Goal(domain="cpu"), Budget(max_tokens=0))
    tb.expand("alert_high_cpu")
    r = tb.inspect("postmortem_cpu_runaway")
    print("  ok =", r["ok"], "->", r["message"][:70])
    assert r["ok"] is False
    print("\n[search_session] all guardrails fired ✓")
