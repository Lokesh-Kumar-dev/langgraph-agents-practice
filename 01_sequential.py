from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from llm_helper import ask_llm


class State(TypedDict):
    text: str
    word_count: int
    summary: str
    translation: str


# 2. NODES -------------------------
def clean(state: State):
    print("-> clean (plain Python)")
    return {"text": " ".join(state["text"].split())}


def count(state: State):
    print("-> count (plain Python)")
    # Reads the CLEANED text from the previous node: nodes "talk" through state.
    return {"word_count": len(state["text"].split())}


def summarize(state: State):
    print("-> summarize (LLM)")
    summary = ask_llm(
        "Summarize the text in ONE short sentence.",
        state["text"],
        fallback=lambda: " ".join(state["text"].split()[:8]) + "...",
    )
    return {"summary": summary}


def translate(state: State):
    print("-> translate (LLM)  [reads the summary written by the previous node]")
    translation = ask_llm(
        "Translate the text into Hindi. Output only the translation.",
        state["summary"],
        fallback=lambda: f"[Hindi translation of: {state['summary']}]",
    )
    return {"translation": translation}


# 3. BUILD: a StateGraph is a "builder". Nothing runs yet.
graph = StateGraph(State)
graph.add_node("clean", clean)               # add_node(name, function)
graph.add_node("count", count)
graph.add_node("summarize", summarize)
graph.add_node("translate", translate)

graph.add_edge(START, "clean")               # add_edge(from, to)
graph.add_edge("clean", "count")
graph.add_edge("count", "summarize")
graph.add_edge("summarize", "translate")
graph.add_edge("translate", END)

# compile() validates the graph and returns a runnable object.
app = graph.compile()

if __name__ == "__main__":
    print(app.get_graph().draw_mermaid())      # paste into https://mermaid.live
    result = app.invoke({"text": "  Graphs   make agent   workflows easy to see, test and "
                                 "debug, because every step is a visible node.  "})
    print("\nFINAL STATE:")
    for k, v in result.items():
        print(f"  {k:12}: {v}")
