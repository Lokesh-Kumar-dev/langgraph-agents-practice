"""
10 - SUPERVISOR / MULTI-AGENT  (an LLM manager routing with Command)
====================================================================

WHAT IS THIS EXAMPLE FOR?
    Coordinating several specialist LLM "agents" with one manager. The
    SUPERVISOR (an LLM) looks at the progress so far and decides who works
    next; each specialist does its job and reports back.

                 +----------------------------+
                 v                            |
        START -> supervisor --> researcher ---+
                    |   \\----> writer --------+
                    |    \\---> editor --------+
                    +--> END   (when everything is done)

NEW CONCEPT: Command(goto=..., update=...)
    Until now routing and state updates were separate (node returns a dict;
    a router picks the next node). A node can return ONE object doing BOTH:

        return Command(goto="writer", update={"notes": "..."})
                       ^ where next   ^ what to change in the state

    The decision lives with the work, and the graph needs fewer edges: only
    add_edge(START, "supervisor"); the other routes are declared by Commands.

    TYPE HINT MATTERS: `-> Command[Literal["researcher", ...]]` tells
    LangGraph (and the diagram) which nodes this node may jump to.

THE SUPERVISOR IS AN LLM
    It receives a progress report and answers with a structured `NextStep`
    (a Pydantic Literal), so its choice is always a valid node name.
    GUARD: `steps` caps the number of supervisor decisions, because an LLM
    manager can loop forever.

Needs:  export OPENAI_API_KEY=...      Run:  python 10_supervisor_agents.py
"""
from typing import Literal, TypedDict
from pydantic import BaseModel
from langgraph.graph import StateGraph, START, END
from langgraph.types import Command
from llm_helper import ask_llm, ask_structured

MAX_STEPS = 8


class NextStep(BaseModel):
    next: Literal["researcher", "writer", "editor", "FINISH"]


class State(TypedDict, total=False):      # total=False: keys may be missing
    topic: str
    notes: str       # produced by researcher
    article: str     # produced by writer
    review: str      # produced by editor
    steps: int


def supervisor(state: State) -> Command[Literal["researcher", "writer", "editor", "__end__"]]:
    progress = (f"Topic: {state['topic']}\n"
                f"notes done: {'notes' in state}\narticle done: {'article' in state}\n"
                f"review done: {'review' in state}")

    def rule():                            # offline stand-in for the LLM manager
        for key, who in (("notes", "researcher"), ("article", "writer"), ("review", "editor")):
            if key not in state:
                return NextStep(next=who)
        return NextStep(next="FINISH")

    decision = ask_structured(
        "You supervise a researcher, a writer and an editor. Work must happen in that order: "
        "notes, then article, then review. Pick who works next, or FINISH when all three are done.",
        progress, NextStep, fallback=rule).next
    steps = state.get("steps", 0) + 1
    nxt = END if (decision == "FINISH" or steps > MAX_STEPS) else decision
    print(f"[supervisor] -> {nxt}")
    return Command(goto=nxt, update={"steps": steps})


# Each specialist does its job and sends control back to the supervisor.
def researcher(state: State) -> Command[Literal["supervisor"]]:
    notes = ask_llm("You are a researcher. List 3 key facts, one line each.", state["topic"],
                    fallback=lambda: f"3 key facts about {state['topic']}")
    return Command(goto="supervisor", update={"notes": notes})


def writer(state: State) -> Command[Literal["supervisor"]]:
    article = ask_llm("You are a writer. Write a 3-sentence article from the notes.", state["notes"],
                      fallback=lambda: f"Article based on: {state['notes']}")
    return Command(goto="supervisor", update={"article": article})


def editor(state: State) -> Command[Literal["supervisor"]]:
    review = ask_llm("You are an editor. Give one sentence of feedback on the article.",
                     state["article"], fallback=lambda: "Looks great, publish it.")
    return Command(goto="supervisor", update={"review": review})


graph = StateGraph(State)
graph.add_node("supervisor", supervisor)
graph.add_node("researcher", researcher)
graph.add_node("writer", writer)
graph.add_node("editor", editor)
graph.add_edge(START, "supervisor")        # the ONLY hand-written edge
app = graph.compile()

if __name__ == "__main__":
    print(app.get_graph().draw_mermaid())
    out = app.invoke({"topic": "Black holes"})
    for k in ("notes", "article", "review"):
        print(f"\n{k.upper()}:\n{out[k]}")
