"""
12 - PLAN-AND-EXECUTE AGENT
===========================

AGENT TYPE: Planner + Executor (+ Re-planner)

WHAT IS IT?
    Instead of deciding one action at a time (ReAct), the agent first WRITES A
    FULL PLAN, then executes the steps one by one, and after each step checks
    whether the plan still makes sense.

        START -> planner -> executor -> replan --(steps left)--> executor
                                           |
                                           +--(no steps left)--> respond -> END

WHY / WHEN
    + Long, multi-step tasks: the plan keeps the agent on track.
    + Cheaper: only the PLANNER needs a big, smart model; the executor handles
      one small step at a time (can be a smaller model).
    + Easier to debug and to show to a user ("here's my plan - OK?").
    - Less flexible than ReAct if the world surprises you (that is what the
      re-planner is for).

STATE DESIGN (reducers again!)
    plan        : list of steps still TO DO      (overwritten each time)
    past_steps  : list of steps DONE + results   (reducer operator.add:
                  every executor run APPENDS - see example 02)

TASK USED: "How many times larger is India's population than Japan's?"
The executor looks facts up in a tiny dictionary (stand-in for a search tool).

Needs:  export OPENAI_API_KEY=...      Run:  python 12_plan_and_execute.py
"""
import operator
import re
from typing import Annotated, TypedDict
from langgraph.graph import StateGraph, START, END
from llm_helper import ask_llm, parse_lines

FACTS = {"india": 1_430_000_000, "japan": 124_000_000}      # stand-in "search tool"


class State(TypedDict):
    task: str
    plan: list[str]
    past_steps: Annotated[list[str], operator.add]
    answer: str


def planner(state: State):
    """Write the WHOLE plan up front. (Smart/expensive model goes here.)"""
    text = ask_llm(
        "You are a planner. Break the task into 3-5 short steps. "
        "Output ONLY the steps, one per line.",
        state["task"],
        fallback=lambda: (
            "1. Look up the population of India\n"
            "2. Look up the population of Japan\n"
            "3. Compute how many times larger India is than Japan"
        ),
    )
    plan = parse_lines(text)
    print("[planner] plan:", plan)
    return {"plan": plan}


def executor(state: State):
    """Do ONLY the first step. Gets earlier results as context."""
    step, rest = state["plan"][0], state["plan"][1:]
    context = "\n".join(state["past_steps"])

    def simulate():                                   # scripted "tool use"
        s = step.lower()
        for name, pop in FACTS.items():
            if f"population of {name}" in s:
                return f"{name.title()} population = {pop:,}"
        if "compute" in s or "times larger" in s:
            nums = [int(x.replace(",", "")) for x in re.findall(r"= ([\d,]+)", context)]
            return f"Ratio = {nums[0] / nums[1]:.1f}x"
        return "done"

    result = ask_llm(
        "Execute ONLY this step using the context of earlier results. Be brief.",
        f"Step: {step}\nContext so far:\n{context}",
        fallback=simulate,
    )
    print(f"[executor] {step}  ->  {result}")
    # plan shrinks (overwrite), past_steps grows (reducer appends)
    return {"plan": rest, "past_steps": [f"{step} -> {result}"]}


def replan(state: State):
    """After each step: should the REMAINING plan change?
    Real LLM: may reorder / add / drop steps, or return nothing when done.
    Scripted version keeps the plan unchanged."""
    text = ask_llm(
        "Given the task, completed steps and remaining steps, output the updated "
        "REMAINING steps one per line. Output nothing if the task is complete.",
        f"Task: {state['task']}\nDone:\n" + "\n".join(state["past_steps"])
        + "\nRemaining:\n" + "\n".join(state["plan"]),
        fallback=lambda: "\n".join(state["plan"]),
    )
    return {"plan": parse_lines(text)}


def more_steps(state: State) -> str:
    return "executor" if state["plan"] else "respond"


def respond(state: State):
    answer = ask_llm(
        "Write the final answer to the task using the completed steps.",
        f"Task: {state['task']}\n" + "\n".join(state["past_steps"]),
        fallback=lambda: "India's population is about "
                         + state["past_steps"][-1].split("= ")[-1] + " Japan's.",
    )
    return {"answer": answer}


graph = StateGraph(State)
graph.add_node("planner", planner)
graph.add_node("executor", executor)
graph.add_node("replan", replan)
graph.add_node("respond", respond)

graph.add_edge(START, "planner")
graph.add_edge("planner", "executor")
graph.add_edge("executor", "replan")
graph.add_conditional_edges("replan", more_steps, {"executor": "executor", "respond": "respond"})
graph.add_edge("respond", END)
app = graph.compile()

if __name__ == "__main__":
    print(app.get_graph().draw_mermaid())
    out = app.invoke({"task": "How many times larger is India's population than Japan's?",
                      "past_steps": []})
    print("\nANSWER:", out["answer"])
