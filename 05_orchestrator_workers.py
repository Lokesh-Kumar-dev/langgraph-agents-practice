"""
05 - ORCHESTRATOR-WORKER  (dynamic parallelism with Send)
=========================================================

WHAT IS THIS EXAMPLE FOR?
    Splitting a big task into sub-tasks WHEN YOU DON'T KNOW HOW MANY IN
    ADVANCE. An LLM (the orchestrator) plans the report sections - maybe 3,
    maybe 6 - then one LLM worker writes each section IN PARALLEL, and a
    synthesizer stitches them together.

        START -> orchestrator (LLM) --Send--> worker (LLM) x N --> synthesizer -> END

HOW IS THIS DIFFERENT FROM EXAMPLE 02?
    In 02 we wrote three edges by hand: the number of branches was FIXED when
    we built the graph. Here the number of workers is decided at RUNTIME by
    the LLM's plan. That needs the `Send` API.

THE `Send` API
    Send("node_name", payload_dict) = "start one run of that node with THIS
    payload as input". A router can return a LIST of Sends -> LangGraph
    launches them all in parallel. The payload is a PRIVATE input for that
    worker (here {"section": ...}), not the whole state - hence the separate
    small TypedDict `WorkerInput`.

HOW RESULTS COME BACK (reducers again!)
    All workers write to `results`. They run in parallel, so `results` needs a
    reducer (operator.add) - the lesson from example 02. Workers finish in
    random order, so the synthesizer re-orders them.

Needs:  export OPENAI_API_KEY=...      Run:  python 05_orchestrator_workers.py
"""
import operator
import time
from typing import Annotated, TypedDict
from pydantic import BaseModel, Field
from langgraph.graph import StateGraph, START, END
from langgraph.types import Send
from llm_helper import ask_llm, ask_structured


class Plan(BaseModel):
    """Structured output: the orchestrator must return a list of section titles."""
    sections: list[str] = Field(description="3 to 5 short section titles for the report")


class State(TypedDict):
    topic: str
    sections: list[str]                           # the PLAN, written by orchestrator
    results: Annotated[list[str], operator.add]   # reducer: workers append here
    final: str


class WorkerInput(TypedDict):
    """The small private input each worker receives via Send."""
    section: str
    topic: str


def orchestrator(state: State):
    """PLANNER: ask the LLM to break the topic into sections."""
    plan = ask_structured("You plan reports. Break the topic into report sections.",
                          state["topic"], Plan,
                          fallback=lambda: Plan(sections=["Introduction", "History",
                                                          "How it works", "Future"]))
    print(f"[orchestrator] planned {len(plan.sections)} sections: {plan.sections}")
    return {"sections": plan.sections}


def assign_workers(state: State):
    """ROUTER returning one Send per section -> N parallel workers.
    Change the plan to 2 or 10 sections and the graph adapts by itself."""
    return [Send("worker", {"section": s, "topic": state["topic"]}) for s in state["sections"]]


def worker(state: WorkerInput):
    """Does ONE sub-task. The same code runs N times with different input."""
    def offline():
        time.sleep(1)
        return "(text about this section)"
    text = ask_llm("You are a report writer. Write exactly 2 sentences for the given section.",
                   f"Report topic: {state['topic']}\nSection: {state['section']}", fallback=offline)
    print(f"[worker] wrote '{state['section']}'")
    return {"results": [f"## {state['section']}\n{text}"]}


def synthesizer(state: State):
    """After ALL workers finish: restore plan order (parallel = random order)."""
    order = {s: i for i, s in enumerate(state["sections"])}

    def position(block: str) -> int:
        title = block.split("\n")[0][3:]
        return order.get(title, 99)

    ordered = sorted(state["results"], key=position)
    return {"final": f"# {state['topic']}\n\n" + "\n\n".join(ordered)}


graph = StateGraph(State)
graph.add_node("orchestrator", orchestrator)
graph.add_node("worker", worker)
graph.add_node("synthesizer", synthesizer)

graph.add_edge(START, "orchestrator")
# 3rd argument lists possible targets so the graph can be drawn/validated even
# though the NUMBER of Sends is dynamic.
graph.add_conditional_edges("orchestrator", assign_workers, ["worker"])
graph.add_edge("worker", "synthesizer")
graph.add_edge("synthesizer", END)

app = graph.compile()

if __name__ == "__main__":
    print(app.get_graph().draw_mermaid())
    t = time.time()
    out = app.invoke({"topic": "Solar Energy", "results": []})
    print("\n" + out["final"])
    print(f"\nTook {time.time() - t:.1f}s (workers ran in parallel)")
