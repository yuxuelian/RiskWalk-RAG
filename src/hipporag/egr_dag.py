"""Formal Dependency DAG construction and deterministic topological-frontier breakpoint solver.

Replaces LLM-guessed `blocked` states and breakpoint `step_id` with a deterministic
graph traversal over the sub-question dependency DAG G_Q = (V_Q, E_Q), and extracts
the solved parent-node entity anchor set E_anchor^(t) = union_{u in Pa(v*)} E(u)
to drive the anchor-guided residual PPR re-walk.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Set, Tuple


_REF_PATTERNS = (
    re.compile(r"\b(?:sub[\s-]?question|step|question|answer|entity|person|film|place|item)\s*#?(\d+)\b", re.I),
    re.compile(r"#(\d+)\b"),
    re.compile(r"\bfrom\s+(?:sub[\s-]?question|step)\s+(\d+)\b", re.I),
)

_COMPARISON_HINTS = re.compile(
    r"\b(?:both|same|earlier|later|older|younger|more|less|higher|lower|longer|shorter|compare|which\s+of\s+the\s+two|shared|common)\b",
    re.I,
)


@dataclass(frozen=True)
class DependencyDAG:
    """Explicit acyclic dependency graph G_Q = (V_Q, E_Q) over 1-indexed sub-questions."""
    nodes: Tuple[int, ...]
    parents: Dict[int, Tuple[int, ...]]  # v -> tuple of parent node IDs u with (u -> v) in E_Q
    edges: Tuple[Tuple[int, int], ...]

    def ancestors(self, node_id: int) -> Set[int]:
        visited: Set[int] = set()
        stack = list(self.parents.get(node_id, ()))
        while stack:
            u = stack.pop()
            if u not in visited:
                visited.add(u)
                stack.extend(self.parents.get(u, ()))
        return visited


def build_dependency_dag(sub_queries: Sequence[str], original_query: str = "") -> DependencyDAG:
    """Construct an explicit acyclic dependency DAG G_Q = (V_Q, E_Q) from sub-questions.

    Rules (strictly acyclic: only edges u -> v with 1 <= u < v <= n):
    1. Explicit step/sub-question references (e.g., 'subquestion 1', '#2') add edge (u -> v).
    2. Comparison/convergence final step (when n >= 3 and comparison cues appear) depends on
       all preceding leaf branches that have no outgoing edges yet.
    3. Any remaining non-root step with no explicit reference and anaphoric/pronoun cues
       ('that ', 'this ', 'their ', 'his ', 'her ', 'its ') depends on the immediately preceding step (v-1 -> v).
    """
    n = len(sub_queries)
    nodes = tuple(range(1, n + 1))
    parents_map: Dict[int, Set[int]] = {i: set() for i in nodes}

    for v in range(2, n + 1):
        text = str(sub_queries[v - 1])
        for pat in _REF_PATTERNS:
            for m in pat.finditer(text):
                u = int(m.group(1))
                if 1 <= u < v:
                    parents_map[v].add(u)

        # Anaphoric reference fallback: depends on previous step if no explicit ref found
        if not parents_map[v] and re.search(r"\b(?:that|this|these|those|his|her|its|their|the\s+above|the\s+same)\b", text, re.I):
            parents_map[v].add(v - 1)

    # Comparison / convergence structure: if the final step synthesizes two parallel branches
    if n >= 3 and (_COMPARISON_HINTS.search(sub_queries[-1]) or _COMPARISON_HINTS.search(original_query)):
        out_deg = {i: 0 for i in nodes}
        for v, ps in parents_map.items():
            for u in ps:
                out_deg[u] += 1
        leaves = [u for u in range(1, n) if out_deg[u] == 0]
        if len(leaves) >= 2:
            parents_map[n].update(leaves)

    # For linear 2-hop chains where step 2 has no explicit ref and no comparison cue, keep sequential edge
    if n == 2 and not parents_map[2] and not _COMPARISON_HINTS.search(original_query):
        parents_map[2].add(1)

    parents_frozen = {v: tuple(sorted(ps)) for v, ps in parents_map.items()}
    edges = tuple((u, v) for v in nodes for u in parents_frozen[v])
    return DependencyDAG(nodes=nodes, parents=parents_frozen, edges=edges)


def propagate_blocked_and_frontier(
    dag: DependencyDAG,
    steps: List[Dict],
) -> Tuple[List[Dict], Optional[int], List[str]]:
    """Deterministically propagate `blocked` status on G_Q and locate topological frontier v*.

    - A node v whose status is not 'supported' is marked 'blocked' iff at least one
      parent u in Pa(v) is not 'supported'.
    - The topological frontier F(G_Q) consists of all unresolved nodes v whose parents
      are all 'supported'.
    - The earliest executable breakpoint v* is min(F(G_Q)) (or 0 if all nodes are supported).
    - The anchor entity set E_anchor^(t) is collected from the solved answers of Pa(v*)
      (or all supported ancestors if Pa(v*) is empty).
    """
    status_by_id = {int(s["step_id"]): s.get("status", "missing") for s in steps}
    answer_by_id = {int(s["step_id"]): s.get("answer") for s in steps}

    # Topological order is 1..n because every edge satisfies u < v
    updated_steps: List[Dict] = []
    frontier: List[int] = []
    for s in steps:
        vid = int(s["step_id"])
        st = status_by_id[vid]
        if st == "supported":
            updated_steps.append(s)
            continue
        pa = dag.parents.get(vid, ())
        if any(status_by_id.get(u) != "supported" for u in pa):
            status_by_id[vid] = "blocked"
            updated_steps.append({**s, "status": "blocked", "answer": None, "evidence_ids": [], "evidence_quotes": []})
        else:
            # All parents are supported; node is on the executable topological frontier
            if st == "blocked":
                status_by_id[vid] = "missing"
                updated_steps.append({**s, "status": "missing"})
            else:
                updated_steps.append(s)
            frontier.append(vid)

    if not frontier:
        # All steps supported -> breakpoint 0 (final synthesis)
        v_star = 0 if all(status_by_id[v] == "supported" for v in dag.nodes) else None
    else:
        v_star = min(frontier)

    # Extract parent-node entity anchors E_anchor = union_{u in Pa(v*)} E(u)
    anchor_nodes: List[int] = []
    if v_star is not None and v_star > 0:
        anchor_nodes = list(dag.parents.get(v_star, ()))
        if not anchor_nodes:
            # Fallback to any already-supported preceding steps
            anchor_nodes = [u for u in dag.nodes if u < v_star and status_by_id.get(u) == "supported"]
    elif v_star == 0:
        anchor_nodes = [u for u in dag.nodes if status_by_id.get(u) == "supported"]

    anchors: List[str] = []
    for u in anchor_nodes:
        ans = answer_by_id.get(u)
        if isinstance(ans, str) and ans.strip():
            anchors.append(ans.strip())

    return updated_steps, v_star, anchors
