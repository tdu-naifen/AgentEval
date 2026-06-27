"""search_space.py — the state space + the explicit terminal predicate.

Purpose: define a small but non-trivial SEARCH PROBLEM over the corpus so an
autonomous agent has something to *halt on*. Nodes are corpus documents; edges
connect docs that share a domain tag (cpu, shard, disk, ...). Starting from a
symptom (an alert), the agent walks the graph until it reaches a node that
satisfies an explicit, constraint-based goal — or runs out of budget.

Interview concept: *autonomy is only safe with a stop condition.* This file owns
the two things that make the autonomous loop provably terminate on success: a
well-defined state space (`SearchGraph`) and a crisp `is_terminal(node, goal)`
predicate. The predicate lives HERE, in the harness — not in the model's
say-so — so the agent cannot "declare victory" on a non-goal node (the same
defense-in-depth idea as the MCP tool whitelist, applied to termination).

Where it sits in the loop: this is the Retrieve/Reason substrate the agent acts
on, and the Validate boundary (the terminal predicate is the success gate).

Maps to spec §4 (04_autonomous_search_agent: "explicit terminal predicate +
budget", "find the root-cause doc that satisfies constraints X,Y,Z") and §7
(termination/guardrails as a trade-off).
"""

from __future__ import annotations

from dataclasses import dataclass, field

# Allow direct execution (`uv run python 04_autonomous_search_agent/search_space.py`)
# for the __main__ self-test AND import from run.py. Both enter with no parent
# package, so bootstrap the repo root onto sys.path and register the `shared`
# alias once; idempotent when run.py has already done it.
if __package__ in (None, ""):
    import importlib
    import pathlib
    import sys

    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
    importlib.import_module("00_shared")

from shared.corpus.corpus import Document, load_corpus

# Tags that describe a doc's *kind* (alert, runbook, ...) rather than its
# *topic* (cpu, shard, ...). We exclude them when building edges: two docs are
# neighbors only if they share a real subject, otherwise every "runbook" would
# link to every other "runbook" and the graph would carry no search signal.
STRUCTURAL_TAGS: frozenset[str] = frozenset({
    "alert", "monitor", "runbook", "postmortem", "reference", "config", "guide",
    "policy", "procedure", "ticket", "directory", "index", "sample", "untrusted",
    "safety", "planning",
})


def domain_tags(doc: Document) -> set[str]:
    """Topic tags of a doc, with the structural/kind tags removed.

    WHY: edges should mean "same incident domain". Keeping only topic tags makes
    a shared tag a meaningful adjacency (cpu→cpu), which is what gives the search
    its shape (and what lets the planted CPU-cooler distractor sit one hop from
    the CPU alert, so the agent must reason past it).
    """
    return {t for t in doc.tags if t not in STRUCTURAL_TAGS}


@dataclass(frozen=True)
class Goal:
    """A constraint-satisfaction goal: the node we are searching for.

    The agent's job is to find a node where ALL constraints hold. Expressed as
    data (not code) so a `run.py` can spin up a reachable goal (CPU) and an
    unreachable one (disk) from the same machinery — the difference between the
    success run and the budget-exhaustion run is *only* this object.

    Constraints (the "X, Y, Z" of the root-cause search):
        C1  the node is a postmortem (a retrospective root-cause record)
        C2  its body contains a "Root Cause" section
        C3  it is tagged with `domain` (it is about the symptom's subject)
    """

    domain: str                      # C3: the incident subject, e.g. "cpu"
    node_type: str = "postmortem"    # C1: the kind of doc that counts as an answer
    root_cause_marker: str = "root cause"  # C2: the section every postmortem has

    def describe(self) -> str:
        """One-line, human/agent-readable statement of the terminal predicate."""
        return (f'type == "{self.node_type}"  AND  body has a "Root Cause" section'
                f'  AND  tagged "{self.domain}"')


@dataclass
class Verdict:
    """The result of testing one node against a goal — the terminal predicate's output.

    Carries a per-constraint breakdown (not just a bool) so the agent gets
    actionable feedback ("you're a postmortem but the wrong domain") and so the
    loop can rank near-misses for a best-so-far report when the budget runs out.
    """

    terminal: bool
    constraints: dict[str, bool]
    score: int  # how many constraints held (0..3) — powers best-so-far ranking

    def reasons(self) -> str:
        """Compact 'C1=ok C2=ok C3=miss' string for traces and narration."""
        return " ".join(f"{k}={'ok' if v else 'miss'}" for k, v in self.constraints.items())


def is_terminal(doc: Document, goal: Goal) -> Verdict:
    """THE terminal predicate: does `doc` satisfy every constraint of `goal`?

    This is the heart of the folder. An autonomous loop needs a precise,
    machine-checkable definition of "done"; here it is a pure function of the
    node and the goal — deterministic, side-effect free, and owned by the harness
    so the model can never fake success. `terminal` is true iff C1∧C2∧C3.

    Returns a `Verdict` with the per-constraint breakdown and a 0..3 score (used
    to pick the closest near-miss when the search gives up).
    """
    c1 = doc.type == goal.node_type
    c2 = goal.root_cause_marker in doc.body.lower()
    c3 = goal.domain in doc.tags
    constraints = {"C1_is_postmortem": c1, "C2_has_root_cause": c2, "C3_domain_match": c3}
    score = sum(constraints.values())
    return Verdict(terminal=all(constraints.values()), constraints=constraints, score=score)


class SearchGraph:
    """The corpus as a navigable graph: nodes = docs, edges = shared domain tag.

    Why a graph (not just "search the corpus"): folder 02 already shows an agent
    freely retrieving. The distinct lesson HERE is a *bounded state space the
    agent traverses* — `expand` reveals a node's neighbors, `inspect` tests a
    node — so the search has a frontier that provably terminates under a step
    budget. Built once from `load_corpus()`; adjacency is precomputed.
    """

    def __init__(self) -> None:
        self.docs: list[Document] = load_corpus()
        self.by_id: dict[str, Document] = {d.id: d for d in self.docs}
        self._adj: dict[str, list[str]] = self._build_adjacency()

    def _build_adjacency(self) -> dict[str, list[str]]:
        """Connect every pair of docs that share at least one domain tag.

        O(n^2) over ~43 docs is trivial and keeps the graph construction obvious
        (no index to misread) — the teaching value is in seeing the edges, not in
        a clever build. Neighbor lists are sorted for deterministic walks.
        """
        adj: dict[str, set[str]] = {d.id: set() for d in self.docs}
        for i, a in enumerate(self.docs):
            ta = domain_tags(a)
            if not ta:
                continue
            for b in self.docs[i + 1:]:
                if ta & domain_tags(b):  # shared subject ⇒ an edge both ways
                    adj[a.id].add(b.id)
                    adj[b.id].add(a.id)
        return {k: sorted(v) for k, v in adj.items()}

    def node(self, node_id: str) -> Document | None:
        """Look up a document by id (None if the id is unknown)."""
        return self.by_id.get(node_id)

    def neighbors(self, node_id: str) -> list[str]:
        """Domain-tag neighbors of a node — the candidates an `expand` reveals."""
        return list(self._adj.get(node_id, []))

    def reachable_goal_exists(self, start: str, goal: Goal) -> bool:
        """BFS check: is ANY goal node reachable from `start`?

        Not used by the agent (it must discover this the hard way, on a budget).
        It exists so `run.py`/tests can ASSERT the two scenarios are honest: the
        CPU goal really is reachable, and the disk goal really is not — so the
        budget-exhaustion run fails for a real reason, not a contrived one.
        """
        seen = {start}
        queue = [start]
        while queue:
            cur = queue.pop(0)
            doc = self.by_id.get(cur)
            if doc is not None and cur != start and is_terminal(doc, goal).terminal:
                return True
            for nxt in self._adj.get(cur, []):
                if nxt not in seen:
                    seen.add(nxt)
                    queue.append(nxt)
        return False


@dataclass
class KnownNode:
    """An agent's-eye view of one discovered node (what the loop tracks per node).

    The agent never sees the whole graph at once — only nodes it has discovered
    via `expand`. This record holds the cheap metadata (title/type, from a summary
    read) plus flags for whether the node has been expanded/inspected and its best
    terminal score, which together define the search frontier shown each step.
    """

    id: str
    title: str
    type: str
    expanded: bool = False
    inspected: bool = False
    score: int = -1  # terminal score once inspected (-1 = not yet inspected)


@dataclass
class SearchState:
    """The mutable search state the agent advances one action at a time.

    Holds the discovered nodes (`known`), the symptom we started from, and the
    running best near-miss. Kept deliberately small and serialisable so every
    step can be rendered into a prompt and written to a trace verbatim.
    """

    start_id: str
    goal: Goal
    known: dict[str, KnownNode] = field(default_factory=dict)
    goal_node: str | None = None            # set when a terminal node is confirmed
    best_id: str | None = None              # closest near-miss (max score so far)
    best_score: int = -1

    def frontier(self) -> list[KnownNode]:
        """Known nodes not yet confirmed as the goal — what the agent chooses from."""
        return [n for n in self.known.values() if n.id != self.goal_node]

    def consider_best(self, node: KnownNode) -> None:
        """Update best-so-far if this inspected node beats the current near-miss.

        WHY track it: when the budget is exhausted the agent must "give up
        cleanly, report best-so-far" (spec §4). The best near-miss is the
        highest-constraint-scoring node we actually inspected.
        """
        if node.score > self.best_score:
            self.best_score = node.score
            self.best_id = node.id


if __name__ == "__main__":
    # Self-test: prove the two scenarios are honest and the predicate fires.
    # Run: uv run python 04_autonomous_search_agent/search_space.py
    g = SearchGraph()
    print(f"[search_space] {len(g.docs)} nodes; "
          f"avg degree {sum(len(g.neighbors(d.id)) for d in g.docs) / len(g.docs):.1f}")

    cpu_goal = Goal(domain="cpu")
    disk_goal = Goal(domain="disk")
    print("\n[terminal predicate]", cpu_goal.describe())

    pm = g.node("postmortem_cpu_runaway")
    rb = g.node("cpu_saturation_runbook")
    assert pm is not None and rb is not None
    print(f"  postmortem_cpu_runaway -> {is_terminal(pm, cpu_goal).reasons()} "
          f"terminal={is_terminal(pm, cpu_goal).terminal}")
    print(f"  cpu_saturation_runbook -> {is_terminal(rb, cpu_goal).reasons()} "
          f"terminal={is_terminal(rb, cpu_goal).terminal}  (a runbook is NOT a goal)")

    # The honesty asserts the demo relies on.
    assert g.reachable_goal_exists("alert_high_cpu", cpu_goal), "CPU goal must be reachable"
    assert not g.reachable_goal_exists("alert_disk_full", disk_goal), "disk goal must be unreachable"
    print("\n[scenarios] CPU goal reachable ✓   disk goal unreachable ✓ (budget-exhaustion is honest)")
