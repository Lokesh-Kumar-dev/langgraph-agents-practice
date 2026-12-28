"""
15 - PROMPT CHAINING WITH A GATE  (a "workflow", not a free agent)
==================================================================

AGENT TYPE: Fixed pipeline of LLM steps with programmatic CHECKS between them.
            (First pattern in Anthropic's "Building effective agents".)

        START -> outline --(gate: >=3 points?)--yes--> draft -> polish -> END
                                   |
                                   no
                                   v
                                reject -> END

WHAT / WHY
    Split a hard task into a chain of easier ones: outline -> draft -> polish.
    Each LLM call has one small job, so quality goes up. Between steps put a
    GATE: plain Python code that checks the intermediate result. If it is bad,
    STOP EARLY (or retry) instead of wasting calls on garbage.

WORKFLOW vs AGENT
    The path here is decided by YOUR code, not by the model. Predictable,
    cheap, testable. Choose a workflow whenever the steps are known in
    advance; reach for a real agent (ReAct etc.) only when they are not.

Needs:  export OPENAI_API_KEY=...      Run:  python 15_prompt_chain_gate.py     (runs a good case and a failing case)
"""
from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from llm_helper import ask_llm, parse_lines


class State(TypedDict, total=False):
    topic: str
    force_bad_outline: bool      # demo switch: makes the stand-in LLM misbehave
    outline: list[str]
    draft: str
    final: str
    error: str


def outline(state: State):
    text = ask_llm(
        "Write a 3-5 bullet outline for a short blog post. One bullet per line.",
        state["topic"],
        fallback=lambda: "Only one point" if state.get("force_bad_outline") else
        "Why it matters\nHow it works\nCommon mistakes\nQuick checklist",
    )
    return {"outline": parse_lines(text)}


def gate(state: State) -> str:
    """THE GATE: ordinary Python. No LLM, no cost, 100% predictable."""
    return "pass" if len(state["outline"]) >= 3 else "fail"


def reject(state: State):
    return {"error": f"Outline had only {len(state['outline'])} point(s); stopped before spending more calls."}


def draft(state: State):
    text = ask_llm(
        "Write one short paragraph per outline point.",
        f"Topic: {state['topic']}\nOutline:\n" + "\n".join(state["outline"]),
        fallback=lambda: "\n".join(f"{p}: a short paragraph about {state['topic']}." for p in state["outline"]),
    )
    return {"draft": text}


def polish(state: State):
    text = ask_llm(
        "Fix grammar and tighten the wording. Keep the structure.",
        state["draft"],
        fallback=lambda: state["draft"].strip(),
    )
    return {"final": text}


graph = StateGraph(State)
graph.add_node("outline", outline)
graph.add_node("reject", reject)
graph.add_node("draft", draft)
graph.add_node("polish", polish)

graph.add_edge(START, "outline")
graph.add_conditional_edges("outline", gate, {"pass": "draft", "fail": "reject"})
graph.add_edge("draft", "polish")
graph.add_edge("polish", END)
graph.add_edge("reject", END)
app = graph.compile()

if __name__ == "__main__":
    print(app.get_graph().draw_mermaid())
    print("--- good run ---")
    print(app.invoke({"topic": "sunscreen"})["final"])
    print("\n--- gate fails ---")
    print(app.invoke({"topic": "sunscreen", "force_bad_outline": True}).get("error"))


    print(app.get_graph().draw_mermaid())
    print("--- good run ---")
    print(app.invoke({"topic": "sunscreen"})["final"])
    print("\n--- gate fails ---")
    
