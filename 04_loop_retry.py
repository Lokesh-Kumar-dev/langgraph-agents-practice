"""
04 - LOOPS / CYCLES  (generate -> critique -> improve, with LLMs)
=================================================================

WHAT IS THIS EXAMPLE FOR?
    Repeating steps until a quality goal is met. Many real agent patterns are
    loops: "write code -> run tests -> fix", "draft -> self-critique -> rewrite".

        START -> writer (LLM) -> reviewer (LLM) --(good)-----> END
                    ^                   |
                    +------(bad)--------+     (give up after MAX_ATTEMPTS)

WHY GRAPHS (NOT CHAINS) FOR THIS?
    A chain A->B->C only moves forward. A graph may point an edge BACK to an
    earlier node: a CYCLE. Conditional edges (example 03) make the cycle
    controllable: one label means "go back", another means "stop".

ALWAYS ADD A LOOP GUARD
    If the reviewer is never satisfied the loop would run forever (and cost
    real money with OpenAI). We count attempts in the state and stop at
    MAX_ATTEMPTS. LangGraph also has a safety net: `recursion_limit`
    (default 25 steps) raises GraphRecursionError.

STATE AS MEMORY
    `draft`, `feedback` and `attempts` live in the state, so each iteration
    sees what the previous one produced and what the reviewer said.

Needs:  export OPENAI_API_KEY=...      Run:  python 04_loop_retry.py
"""
from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from llm_helper import ask_llm

MAX_ATTEMPTS = 4          # the loop guard
MIN_WORDS = 8


class State(TypedDict):
    task: str
    draft: str
    feedback: str
    attempts: int


def writer(state: State):
    attempts = state["attempts"] + 1
    draft = ask_llm(
        "You write short taglines. Write (or improve) the tagline, following the "
        "reviewer's feedback if there is any. Output only the tagline.",
        f"Task: {state['task']}\nPrevious tagline: {state['draft']}\nReviewer feedback: {state['feedback']}",
        fallback=lambda: (state["draft"] + " more coffee magic").strip(),
    )
    print(f"[writer]   attempt {attempts}: '{draft}'")
    return {"draft": draft, "attempts": attempts}


def reviewer(state: State):
    feedback = ask_llm(
        f"You review taglines. Reply exactly GOOD only if the tagline has at least {MIN_WORDS} "
        "words AND sounds appealing. Otherwise reply with ONE sentence on how to improve it.",
        state["draft"],
        fallback=lambda: "GOOD" if len(state["draft"].split()) >= MIN_WORDS else "Too short, add more words.",
    )
    print(f"[reviewer] {feedback}")
    return {"feedback": feedback}


def decide(state: State) -> str:
    """ROUTER for the loop: stop if good OR out of attempts, else go back."""
    if state["feedback"].strip().upper().startswith("GOOD") or state["attempts"] >= MAX_ATTEMPTS:
        return "done"
    return "retry"


graph = StateGraph(State)
graph.add_node("writer", writer)
graph.add_node("reviewer", reviewer)
graph.add_edge(START, "writer")
graph.add_edge("writer", "reviewer")
graph.add_conditional_edges("reviewer", decide, {"retry": "writer", "done": END})   # the cycle

app = graph.compile()

if __name__ == "__main__":
    print(app.get_graph().draw_mermaid())
    out = app.invoke({"task": "A tagline for a small neighbourhood coffee shop",
                      "draft": "Hello", "feedback": "", "attempts": 0})
    print(f"\nFINAL TAGLINE after {out['attempts']} attempt(s): {out['draft']}")
