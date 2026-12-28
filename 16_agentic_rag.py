"""
16 - AGENTIC / CORRECTIVE RAG  (retrieval that checks and fixes itself)
=======================================================================

AGENT TYPE: Retrieval-Augmented Generation agent with decisions along the way.
            (Variants: Corrective-RAG, Self-RAG, Adaptive-RAG.)

        START -> decide --(no lookup needed)--> direct_answer -> END
                    |
                    v
              +-> retrieve -> grade --(relevant docs)--> generate -> check --(grounded)--> END
              |                 |                                        |
              |            (none relevant)                           (not grounded)
              |                 v                                        v
              +----------- rewrite  (max 2 times, then)  ---------->  give_up -> END

PLAIN RAG vs AGENTIC RAG
    Plain RAG: retrieve top-k chunks -> stuff into prompt -> answer. If the
    search was bad, you still get a confident, wrong answer.
    Agentic RAG adds DECISIONS:
      1. decide   : does this question even need the knowledge base?
      2. grade    : are the retrieved documents actually relevant?
      3. rewrite  : if not, rephrase the query and search again
      4. check    : is the answer supported by the documents?
      5. give_up  : say "I don't know" instead of hallucinating

    The "knowledge base" below is 4 sentences + keyword matching so it runs
    anywhere. In production: a vector store (embeddings) - the graph is the same.

Needs:  export OPENAI_API_KEY=...      Run:  python 16_agentic_rag.py
"""
import re
from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from llm_helper import ask_llm

MAX_REWRITES = 2

DOCS = [
    "An electric vehicle's battery pack usually lasts 8 to 15 years before it needs replacing.",
    "Solar panels convert sunlight into electricity and typically carry a 25 year warranty.",
    "Wind turbines generate power when the wind speed is between 12 and 25 miles per hour.",
    "Heat pumps move heat from outside air into a home, using less energy than a furnace.",
]
STOP = {"how", "do", "does", "what", "is", "the", "of", "a", "an", "to", "in", "are", "and", "it", "s"}
SYNONYMS = {"ev": "electric vehicle", "batteries": "battery", "last": "lasts"}   # for the rewrite


def tokens(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOP and len(t) > 1}


class State(TypedDict, total=False):
    question: str
    query: str
    docs: list[str]
    rewrites: int
    answer: str
    grounded: bool


def decide(state: State) -> str:
    """ROUTER: does this need the knowledge base? (LLM: 'yes'/'no')"""
    verdict = ask_llm(
        "Does answering this require looking up facts about energy or vehicles? Reply yes or no.",
        state["question"],
        fallback=lambda: "no" if state["question"].lower().startswith(("hi", "hello")) else "yes",
    )
    return "retrieve" if verdict.lower().startswith("y") else "direct_answer"


def direct_answer(state: State):
    return {"answer": "Hello! Ask me about electric vehicles, solar, wind or heat pumps."}


def init(state: State):
    return {"query": state["question"], "rewrites": 0}


def retrieve(state: State):
    q = tokens(state["query"])
    scored = sorted(DOCS, key=lambda d: len(q & tokens(d)), reverse=True)
    top = [d for d in scored[:3] if q & tokens(d)]          # anything sharing a word
    print(f"[retrieve] query='{state['query']}' -> {len(top)} candidate(s)")
    return {"docs": top}


def grade(state: State):
    """Keep only RELEVANT docs. Weak keyword hits are filtered out here.
    (LLM version: ask 'is this document relevant? yes/no' for each doc.)"""
    q = tokens(state["query"])
    keep = []
    for d in state["docs"]:
        verdict = ask_llm(
            "Is this document relevant to the question? Reply yes or no.",
            f"Question: {state['query']}\nDocument: {d}",
            fallback=lambda d=d: "yes" if len(q & tokens(d)) >= 2 else "no",
        )
        if verdict.lower().startswith("y"):
            keep.append(d)
    print(f"[grade]    {len(keep)} relevant")
    return {"docs": keep}


def after_grade(state: State) -> str:
    if state["docs"]:
        return "generate"
    return "rewrite" if state["rewrites"] < MAX_REWRITES else "give_up"


def rewrite(state: State):
    """Rephrase the query so it matches how the documents are written."""
    new_q = ask_llm(
        "Rewrite this search query using fuller, more standard terms. Output only the query.",
        state["query"],
        fallback=lambda: " ".join(SYNONYMS.get(w.lower().strip("?"), w.strip("?"))
                                  for w in state["query"].split()),
    )
    print(f"[rewrite]  '{state['query']}' -> '{new_q}'")
    return {"query": new_q, "rewrites": state["rewrites"] + 1}


def generate(state: State):
    ctx = "\n".join(state["docs"])
    answer = ask_llm("Answer using ONLY the documents.", f"Docs:\n{ctx}\nQuestion: {state['question']}",
                     fallback=lambda: f"According to the documents: {state['docs'][0]}")
    return {"answer": answer}


def check(state: State):
    """Hallucination check: is the answer supported by the docs?"""
    v = ask_llm("Is the answer fully supported by the documents? Reply yes or no.",
                f"Docs:\n{chr(10).join(state['docs'])}\nAnswer: {state['answer']}",
                fallback=lambda: "yes")
    return {"grounded": v.lower().startswith("y")}


def after_check(state: State) -> str:
    return "ok" if state["grounded"] else "give_up"


def give_up(state: State):
    return {"answer": "I don't know - I couldn't find reliable information for that."}


graph = StateGraph(State)
for name, fn in [("init", init), ("direct_answer", direct_answer), ("retrieve", retrieve),
                 ("grade", grade), ("rewrite", rewrite), ("generate", generate),
                 ("check", check), ("give_up", give_up)]:
    graph.add_node(name, fn)

graph.add_conditional_edges(START, decide, {"retrieve": "init", "direct_answer": "direct_answer"})
graph.add_edge("init", "retrieve")
graph.add_edge("retrieve", "grade")
graph.add_conditional_edges("grade", after_grade,
                            {"generate": "generate", "rewrite": "rewrite", "give_up": "give_up"})
graph.add_edge("rewrite", "retrieve")                       # the corrective loop
graph.add_edge("generate", "check")
graph.add_conditional_edges("check", after_check, {"ok": END, "give_up": "give_up"})
graph.add_edge("direct_answer", END)
graph.add_edge("give_up", END)
app = graph.compile()

if __name__ == "__main__":
    print(app.get_graph().draw_mermaid())
    for q in ["Hello", "How long do EV batteries last?", "What is the capital of Mars?"]:
        print(f"\n=== Q: {q}")
        print("ANSWER:", app.invoke({"question": q})["answer"])
