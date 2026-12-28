import operator
import time
from typing import Annotated, TypedDict
from langgraph.graph import StateGraph, START, END
from llm_helper import ask_llm


# ===========================================================================
# PART A - WITHOUT a reducer: parallel writes to the same key FAIL.
# ===========================================================================
class BrokenState(TypedDict):
    score: int          # plain key, no reducer


def judge_1(state: BrokenState):
    return {"score": 7}


def judge_2(state: BrokenState):
    return {"score": 9}   # same key, same moment -> conflict!


def build_broken_graph():
    g = StateGraph(BrokenState)
    g.add_node("judge_1", judge_1)
    g.add_node("judge_2", judge_2)
    g.add_edge(START, "judge_1")      # both start together = parallel
    g.add_edge(START, "judge_2")
    g.add_edge("judge_1", END)
    g.add_edge("judge_2", END)
    return g.compile()


# ===========================================================================
# PART B - WITH a built-in reducer (operator.add): results are APPENDED.
# ===========================================================================
class ResearchState(TypedDict):
    topic: str
    facts: Annotated[list[str], operator.add]   # reducer: [] + [a] + [b] + [c]
    report: str


def make_source(tag: str, role: str, canned: str):
    """Factory: builds one parallel LLM node. Same code, different 'role'."""
    def node(state: ResearchState):
        def offline():
            time.sleep(1)                       # pretend the LLM call is slow
            return canned.format(topic=state["topic"])
        fact = ask_llm(role, f"Topic: {state['topic']}\nGive ONE interesting fact, one sentence.",
                       fallback=offline)
        return {"facts": [f"[{tag}] {fact}"]}   # a list with ONE item; reducer concatenates
    return node


wikipedia = make_source("wiki", "You are an encyclopedia. Focus on history and background.",
                        "{topic} has a long history.")
news = make_source("news", "You are a news reporter. Focus on very recent developments.",
                   "{topic} is trending today.")
stats = make_source("stats", "You are a data analyst. Focus on numbers and trends.",
                    "{topic} grew 12% this year.")


def report(state: ResearchState):
    # Runs only AFTER all three branches finished (fan-in), so "facts" holds
    # all three entries. Sort: parallel nodes finish in no guaranteed order.
    facts = "\n".join(sorted(state["facts"]))
    text = ask_llm("Write a 3-sentence briefing that combines these facts.",
                   facts, fallback=lambda: facts)
    return {"report": text}


research = StateGraph(ResearchState)
research.add_node("wikipedia", wikipedia)
research.add_node("news", news)
research.add_node("stats", stats)
research.add_node("report", report)

# FAN-OUT: three edges leave START -> the three nodes run in parallel.
research.add_edge(START, "wikipedia")
research.add_edge(START, "news")
research.add_edge(START, "stats")
# FAN-IN: a LIST as source = "wait until ALL of these are done".
# (Three separate add_edge calls would run `report` three times!)
research.add_edge(["wikipedia", "news", "stats"], "report")
research.add_edge("report", END)

app = research.compile()      # <- the main graph of this file


# ===========================================================================
# PART C - A CUSTOM reducer: write your own merge rule.
# ===========================================================================
def keep_highest(old: int, new: int) -> int:
    """Of all scores written so far, keep only the highest."""
    return max(old, new)


class ScoreState(TypedDict):
    best_score: Annotated[int, keep_highest]


def build_score_graph():
    g = StateGraph(ScoreState)
    for name, score in [("judge_a", 7), ("judge_b", 9), ("judge_c", 4)]:
        g.add_node(name, lambda state, s=score: {"best_score": s})
        g.add_edge(START, name)       # fan-out
        g.add_edge(name, END)
    return g.compile()


if __name__ == "__main__":
    print(app.get_graph().draw_mermaid())

    print("=== PART A: no reducer + parallel writes ===")
    try:
        build_broken_graph().invoke({"score": 0})
    except Exception as e:
        print(f"Failed as expected -> {type(e).__name__}: {str(e)[:90]}...")

    print("\n=== PART B: operator.add reducer, 3 parallel LLM calls ===")
    t = time.time()
    out = app.invoke({"topic": "Electric cars", "facts": []})
    print(out["report"])
    print(f"Took {time.time() - t:.1f}s  (3 LLM calls ran in parallel, + 1 for the report)")

    print("\n=== PART C: custom reducer (keep the highest) ===")
    print("Judges gave 7, 9, 4 ->", build_score_graph().invoke({"best_score": 0}))
