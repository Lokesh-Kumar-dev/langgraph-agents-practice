"""
17 - SWARM / HANDOFF NETWORK  (agents pass the baton to each other)
===================================================================

AGENT TYPE: Multi-agent NETWORK (a.k.a. "swarm"). No boss.

        START -> triage --+--> billing ------+--> tech_support --> END
                          |                  |
                          +--> tech_support -+--> billing ------> END
                          +--> END (can't help)

SUPERVISOR (ex. 10)  vs  SWARM (this file)
    Supervisor: a central manager picks every next step. Easy to control;
                the manager is a bottleneck and must know all agents.
    Swarm     : each agent decides for itself WHO should take over, using a
                HANDOFF. Flexible and decentralised; harder to predict.
                Typical use: customer support (triage -> billing -> tech).

HOW HANDOFF IS IMPLEMENTED
    A handoff is simply `Command(goto="other_agent", update={...})` - the same
    tool as example 10, but returned by the SPECIALISTS themselves, not by a
    manager. With real LLMs you give every agent a "transfer_to_billing"-style
    tool; calling it returns exactly this Command.

STATE
    pending : which departments still need to handle this request
    log     : what each agent did (reducer operator.add -> everybody appends)

Needs:  export OPENAI_API_KEY=...      Run:  python 17_swarm_handoff.py
"""
import operator
from typing import Annotated, Literal, TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.types import Command


class State(TypedDict, total=False):
    request: str
    pending: list[str]
    log: Annotated[list[str], operator.add]


def next_agent(pending: list[str]):
    """Hand off to the next pending department, or finish."""
    return (pending[0], pending[1:]) if pending else (END, [])


def triage(state: State) -> Command[Literal["billing", "tech_support", "__end__"]]:
    r = state["request"].lower()
    pending = []
    if any(w in r for w in ("invoice", "charged", "refund", "bill")):
        pending.append("billing")
    if any(w in r for w in ("crash", "error", "bug", "login")):
        pending.append("tech_support")
    goto, rest = next_agent(pending)
    note = f"triage: needs {pending or 'nobody'}"
    return Command(goto=goto, update={"pending": rest, "log": [note]})


def billing(state: State) -> Command[Literal["tech_support", "__end__"]]:
    goto, rest = next_agent(state["pending"])
    return Command(goto=goto, update={"pending": rest, "log": ["billing: refunded the duplicate charge"]})


def tech_support(state: State) -> Command[Literal["billing", "__end__"]]:
    goto, rest = next_agent(state["pending"])
    return Command(goto=goto, update={"pending": rest, "log": ["tech_support: fixed the login crash"]})


graph = StateGraph(State)
graph.add_node("triage", triage)
graph.add_node("billing", billing)
graph.add_node("tech_support", tech_support)
graph.add_edge(START, "triage")          # only the entry point is wired by hand
app = graph.compile()

if __name__ == "__main__":
    print(app.get_graph().draw_mermaid())
    for req in ["I was charged twice and the app crashes on login",
                "Please refund my last invoice",
                "What is the meaning of life?"]:
        print(f"\nREQUEST: {req}")
        for line in app.invoke({"request": req, "log": []})["log"]:
            print("  ", line)
