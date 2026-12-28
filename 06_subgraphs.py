"""
06 - SUBGRAPHS  (graphs inside graphs)
======================================

WHAT IS THIS EXAMPLE FOR?
    Organising big workflows. A subgraph is a complete graph used as ONE NODE
    inside a bigger graph - like a function you call from another function.
        - REUSE   : build "sentiment analysis" once, use it everywhere
        - CLARITY : the parent graph stays small and readable
        - TEAMS   : different people own different subgraphs
        - AGENTS  : in multi-agent systems each agent is often a subgraph

    You make a subgraph like any graph: build a StateGraph, then .compile().
    The compiled result can be passed to add_node().

TWO WAYS TO CONNECT A SUBGRAPH
    PART A - SHARED KEYS
        Parent and child state have a key with the SAME NAME (`text`), so
        LangGraph passes it in and copies it back automatically.

    PART B - DIFFERENT STATE
        Schemas don't match -> wrap the child in a normal node function that
        (1) maps parent state -> child input, (2) calls child.invoke(),
        (3) maps the child output -> a parent update.

Needs:  export OPENAI_API_KEY=...      Run:  python 06_subgraphs.py
"""
from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from llm_helper import ask_llm

# ===========================================================================
# PART A - subgraph sharing the `text` key with its parent
# ===========================================================================
class CleanState(TypedDict):          # ---- CHILD: strip -> lower (plain Python)
    text: str


def strip(state: CleanState):
    return {"text": state["text"].strip()}


def lower(state: CleanState):
    return {"text": state["text"].lower()}


cleaner = StateGraph(CleanState)
cleaner.add_node("strip", strip)
cleaner.add_node("lower", lower)
cleaner.add_edge(START, "strip")
cleaner.add_edge("strip", "lower")
cleaner.add_edge("lower", END)
cleaner_graph = cleaner.compile()     # compiled child = ready to use as a node


class ParentA(TypedDict):             # ---- PARENT: cleaner(child) -> describe (LLM)
    text: str          # SAME name as in CleanState -> auto-shared with the child
    description: str   # only the parent knows this key


def describe(state: ParentA):
    return {"description": ask_llm("In one sentence, say what this text is about.", state["text"],
                                   fallback=lambda: f"A short text of {len(state['text'])} characters.")}


parent_a = StateGraph(ParentA)
parent_a.add_node("cleaner", cleaner_graph)     # <- a whole graph as ONE node
parent_a.add_node("describe", describe)
parent_a.add_edge(START, "cleaner")
parent_a.add_edge("cleaner", "describe")
parent_a.add_edge("describe", END)
app_a = parent_a.compile()


# ===========================================================================
# PART B - subgraph with its OWN schema, connected through a wrapper node
# ===========================================================================
class SentimentState(TypedDict):      # child: classifies ONE review with an LLM
    review: str
    sentiment: str


def classify(state: SentimentState):
    def offline():
        r = state["review"].lower()
        if any(w in r for w in ("love", "great", "good")):
            return "positive"
        return "negative" if any(w in r for w in ("bad", "slow", "broken")) else "neutral"
    label = ask_llm("Classify the review sentiment. Reply with exactly one word: "
                    "positive, negative or neutral.", state["review"], fallback=offline)
    return {"sentiment": label.lower().strip(".")}


sentiment = StateGraph(SentimentState)
sentiment.add_node("classify", classify)
sentiment.add_edge(START, "classify")
sentiment.add_edge("classify", END)
sentiment_graph = sentiment.compile()


class ParentB(TypedDict):             # parent uses DIFFERENT key names
    reviews: list[str]
    report: str


def analyse_all(state: ParentB):
    """Wrapper node = adapter between the two schemas."""
    labels = [sentiment_graph.invoke({"review": r})["sentiment"]      # map IN / OUT
              for r in state["reviews"]]
    return {"report": ", ".join(f"{l}: {labels.count(l)}" for l in sorted(set(labels)))}


parent_b = StateGraph(ParentB)
parent_b.add_node("analyse_all", analyse_all)
parent_b.add_edge(START, "analyse_all")
parent_b.add_edge("analyse_all", END)
app_b = parent_b.compile()


if __name__ == "__main__":
    print("PART A (shared key):   ", app_a.invoke({"text": "   LangGraph Makes AGENT Workflows Visible  "}))
    print("PART B (wrapper node): ", app_b.invoke({"reviews": ["I love it, great product",
                                                               "Slow and broken, bad experience",
                                                               "It arrived on Tuesday"]}))
    # xray=True draws the INSIDE of subgraphs too.
    print("\nDiagram with subgraph expanded:")
    print(app_a.get_graph(xray=True).draw_mermaid())
