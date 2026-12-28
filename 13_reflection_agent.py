"""
13 - REFLECTION AGENT  (generator + critic)   a.k.a. "evaluator-optimizer"
==========================================================================

AGENT TYPE: Self-improving writer. Two roles, played by the LLM:
    GENERATOR : produces a draft
    CRITIC    : reviews it and says what to improve (or "APPROVED")

        START -> generator -> critic --(APPROVED / max rounds)--> END
                     ^           |
                     +--(critique)+

WHY IT WORKS
    LLMs are usually better at JUDGING a text than at writing it perfectly on
    the first try. Feeding a critique back gives the generator a concrete
    to-do list. Typical uses: essays, code review, translations, SQL, emails.

DIFFERENCE FROM EXAMPLE 04 (loop/retry)
    04 taught the LOOP MECHANICS. Here the loop carries MEANING:
      * two different roles with different prompts,
      * every critique is KEPT in `critiques` (reducer = operator.add) so the
        generator sees the full feedback history, not just the latest note.

DIFFERENCE FROM REFLEXION (example 14)
    Reflection = the critic is the LLM's own opinion.
    Reflexion  = feedback is grounded in the REAL WORLD (tests, tool results).

Needs:  export OPENAI_API_KEY=...      Run:  python 13_reflection_agent.py
"""
import operator
from typing import Annotated, TypedDict
from langgraph.graph import StateGraph, START, END
from llm_helper import ask_llm

MAX_ROUNDS = 4


class State(TypedDict):
    task: str
    draft: str
    critiques: Annotated[list[str], operator.add]    # history of feedback
    rounds: int


def generator(state: State):
    crit = "\n".join(state["critiques"])

    def simulate():                       # scripted: improves per critique
        d = "A water bottle"
        if "material" in crit.lower():
            d += " made of stainless steel"
        if "benefit" in crit.lower():
            d += " that keeps drinks cold for 24 hours"
        return d + "."

    draft = ask_llm(
        "You write short product copy. Improve your previous draft by addressing "
        "ALL the critiques. Output only the new draft.",
        f"Task: {state['task']}\nPrevious draft: {state.get('draft', '')}\nCritiques:\n{crit}",
        fallback=simulate,
    )
    rounds = state["rounds"] + 1
    print(f"[generator] round {rounds}: {draft}")
    return {"draft": draft, "rounds": rounds}


def critic(state: State):
    d = state["draft"].lower()

    def simulate():
        if "steel" not in d:
            return "Mention the material."
        if "cold" not in d:
            return "Mention a concrete benefit."
        return "APPROVED"

    verdict = ask_llm(
        "You are a strict editor. If the draft is excellent reply exactly APPROVED. "
        "Otherwise give ONE specific improvement.",
        f"Task: {state['task']}\nDraft: {state['draft']}",
        fallback=simulate,
    )
    print(f"[critic]    {verdict}")
    return {"critiques": [verdict]}


def should_continue(state: State) -> str:
    if "APPROVED" in state["critiques"][-1] or state["rounds"] >= MAX_ROUNDS:
        return "done"
    return "revise"


graph = StateGraph(State)
graph.add_node("generator", generator)
graph.add_node("critic", critic)
graph.add_edge(START, "generator")
graph.add_edge("generator", "critic")
graph.add_conditional_edges("critic", should_continue, {"revise": "generator", "done": END})
app = graph.compile()

if __name__ == "__main__":
    print(app.get_graph().draw_mermaid())
    out = app.invoke({"task": "Write one sentence of product copy for a water bottle.",
                      "draft": "", "critiques": [], "rounds": 0})
    print("\nFINAL:", out["draft"])
