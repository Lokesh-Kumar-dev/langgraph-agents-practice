"""
20 - TREE OF THOUGHTS / TREE SEARCH AGENT  (explore several options)
====================================================================

AGENT TYPE: Search agent (Tree-of-Thoughts, beam search; LATS is the
            fancier version with Monte-Carlo tree search).

        START --Send x N--> expand --> select --(solved / max depth)--> END
                              ^           |
                              +--Send x N-+   (keep only the best BEAM nodes)

WHY
    ReAct commits to one line of thought. For puzzles, planning, maths and
    code where early choices matter, it's better to try SEVERAL options in
    parallel, SCORE them, keep the most promising, and expand those.

    1. EXPAND : each surviving idea produces several next ideas (in parallel,
                one `Send` each - example 05).
    2. SELECT : score all new ideas and keep the best BEAM_WIDTH. This pruning
                is what keeps the tree from exploding.
    3. Repeat until a solution is found or MAX_DEPTH.

THE DEMO PUZZLE
    Start at 1. Allowed moves: +3, *2, -1. Reach 22 in as few steps as you can.
    "Expand" proposes moves; the scoring function is "how close to 22?".
    With an LLM: expand = "propose 3 next thoughts", select = "rate each 1-10".

REDUCER NOTE
    `candidates` uses operator.add because many parallel expand runs write to
    it. Each entry is tagged with its depth so `select` only looks at the
    newest level.

Needs:  export OPENAI_API_KEY=...      Run:  python 20_tree_of_thoughts.py
"""
import operator
from typing import Annotated, TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.types import Send

TARGET, BEAM_WIDTH, MAX_DEPTH = 22, 3, 8
MOVES = {"+3": lambda v: v + 3, "*2": lambda v: v * 2, "-1": lambda v: v - 1}


class State(TypedDict):
    frontier: list[tuple[int, list[str]]]                          # surviving (value, path)
    candidates: Annotated[list[tuple[int, int, list[str]]], operator.add]   # (depth, value, path)
    depth: int
    solution: list[str]


class ExpandInput(TypedDict):
    value: int
    path: list[str]
    depth: int


def expand(inp: ExpandInput):
    """One thought -> several possible next thoughts."""
    children = [(inp["depth"] + 1, fn(inp["value"]), inp["path"] + [m]) for m, fn in MOVES.items()]
    return {"candidates": children}


def select(state: State):
    """Score + prune: keep the BEAM_WIDTH candidates closest to the target."""
    depth = state["depth"] + 1
    level = [c for c in state["candidates"] if c[0] == depth]
    seen, unique = set(), []
    for _, value, path in sorted(level, key=lambda c: abs(TARGET - c[1])):   # score = distance
        if value not in seen:                                               # drop duplicates
            seen.add(value)
            unique.append((value, path))
    best = unique[:BEAM_WIDTH]
    solution = next((p for v, p in best if v == TARGET), [])
    print(f"[select] depth {depth}: keeping {[v for v, _ in best]}")
    return {"frontier": best, "depth": depth, "solution": solution}


def next_step(state: State):
    """Router that returns END or a LIST of Sends (one per surviving idea)."""
    if state["solution"] or state["depth"] >= MAX_DEPTH:
        return END
    return [Send("expand", {"value": v, "path": p, "depth": state["depth"]})
            for v, p in state["frontier"]]


graph = StateGraph(State)
graph.add_node("expand", expand)
graph.add_node("select", select)
graph.add_conditional_edges(START, next_step, ["expand", END])
graph.add_edge("expand", "select")
graph.add_conditional_edges("select", next_step, ["expand", END])
app = graph.compile()

if __name__ == "__main__":
    print(app.get_graph().draw_mermaid())
    out = app.invoke({"frontier": [(1, [])], "candidates": [], "depth": 0, "solution": []})
    print(f"\nSOLUTION: start 1 -> {' -> '.join(out['solution'])} = {TARGET}"
          if out["solution"] else "\nNo solution found")
