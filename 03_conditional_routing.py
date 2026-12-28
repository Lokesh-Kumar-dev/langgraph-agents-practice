"""
03 - CONDITIONAL EDGES  (if / else for graphs) with an LLM router
=================================================================

WHAT IS THIS EXAMPLE FOR?
    Letting the graph CHOOSE its next step based on the data. An LLM reads the
    user's message, classifies it, and the graph takes a different road.

                          +--> math_handler ------+
        START -> classify +--> greeting_handler --+--> END
                (LLM)     +--> other_handler -----+

NEW CONCEPTS
    ROUTER FUNCTION
        Looks at the state and returns a SHORT LABEL (a string). It does not
        change the state - it only picks the road.

    add_conditional_edges(source_node, router, path_map)
        - source_node : after THIS node finishes, call the router
        - router      : returns a label, e.g. "math"
        - path_map    : dict {label: next_node_name}

    TWO-STEP PATTERN (used a lot in real agents)
        1) a node DECIDES (here: an LLM) and stores the decision in state
        2) a tiny router READS it and picks the edge

    STRUCTURED OUTPUT
        The LLM must answer with exactly one of three labels. Instead of
        parsing text, we give OpenAI a Pydantic schema (`Route`) with a
        Literal type - the reply is guaranteed to be valid. Use this whenever
        code must act on an LLM decision.

Needs:  export OPENAI_API_KEY=...      Run:  python 03_conditional_routing.py
"""
import re
from typing import Literal, TypedDict
from pydantic import BaseModel, Field
from langgraph.graph import StateGraph, START, END
from llm_helper import ask_llm, ask_structured

MATH_PATTERN = r"\d+\s*[-+*/]\s*\d+"


class Route(BaseModel):
    """The schema the LLM must fill in."""
    kind: Literal["math", "greeting", "other"] = Field(
        description="math = arithmetic question, greeting = hello/hi, other = anything else")


class State(TypedDict):
    question: str
    kind: str       # written by `classify`, read by `route`
    answer: str


def rule_based_kind(q: str) -> str:               # offline stand-in for the LLM
    if re.search(MATH_PATTERN, q):
        return "math"
    return "greeting" if any(w in q.lower().split() for w in ("hi", "hello", "hey")) else "other"


def classify(state: State):
    """LLM DECIDES the category and we store it in the state."""
    route = ask_structured("Classify the user's message.", state["question"], Route,
                           fallback=lambda: Route(kind=rule_based_kind(state["question"])))
    print(f"[classify] LLM chose: {route.kind}")
    return {"kind": route.kind}


def route(state: State) -> str:
    """ROUTER: returns a label only; it never updates the state."""
    return state["kind"]


def math_handler(state: State):
    def offline():
        expr = re.search(MATH_PATTERN, state["question"]).group(0)
        return f"{expr} = {eval(expr, {'__builtins__': {}})}"
    return {"answer": ask_llm("Solve the arithmetic. Reply with the result only.",
                              state["question"], fallback=offline)}


def greeting_handler(state: State):
    return {"answer": ask_llm("Reply with a short, friendly greeting.", state["question"],
                              fallback=lambda: "Hello! Ask me a math question.")}


def other_handler(state: State):
    return {"answer": ask_llm("Politely say you only handle greetings and math, in one sentence.",
                              state["question"],
                              fallback=lambda: "Sorry, I only do greetings and math.")}


graph = StateGraph(State)
graph.add_node("classify", classify)
graph.add_node("math_handler", math_handler)
graph.add_node("greeting_handler", greeting_handler)
graph.add_node("other_handler", other_handler)

graph.add_edge(START, "classify")
graph.add_conditional_edges(
    "classify", route,
    {"math": "math_handler", "greeting": "greeting_handler", "other": "other_handler"},
)
for name in ("math_handler", "greeting_handler", "other_handler"):
    graph.add_edge(name, END)

app = graph.compile()

if __name__ == "__main__":
    print(app.get_graph().draw_mermaid())
    for q in ["Hello there", "what is 12 * 7", "Who won the match?"]:
        print(f"Q: {q:22} -> {app.invoke({'question': q})['answer']}\n")
