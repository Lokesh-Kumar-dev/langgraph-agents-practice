"""
19 - MULTI-AGENT DEBATE  (adversarial agents + a judge)
=======================================================

AGENT TYPE: Debate / "society of minds". Agents with OPPOSING roles argue,
            then a neutral judge decides.

        START -> pro -> con --(rounds left)--> pro ...
                          |
                          +--(done)--> judge -> END

WHY IT HELPS
    A single LLM tends to agree with itself. Forcing one agent to attack the
    other's argument surfaces weaknesses and gives more balanced, better
    reasoned answers. Used for fact-checking, risk analysis, red-teaming,
    and choosing between design options.

LESSONS REUSED
    * a loop with a counter (example 04)
    * a shared `transcript` with a reducer so every message is APPENDED
      (example 02) - each debater reads what the other said.

Needs:  export OPENAI_API_KEY=...      Run:  python 19_multi_agent_debate.py
"""
import operator
from typing import Annotated, TypedDict
from langgraph.graph import StateGraph, START, END
from llm_helper import ask_llm

ROUNDS = 3

PRO_SCRIPT = ["Remote work boosts productivity by removing commutes.",
              "Companies save on office costs and can hire talent anywhere.",
              "Flexible hours improve wellbeing and reduce staff turnover."]
CON_SCRIPT = ["Remote work weakens spontaneous teamwork and mentoring.",
              "Isolation and home distractions can hurt focus and mental health.",
              "Collaboration-heavy work still goes better face to face."]


class State(TypedDict):
    topic: str
    transcript: Annotated[list[str], operator.add]     # everyone appends
    round: int
    verdict: str


def debater(side: str, script: list[str]):
    """Factory: builds a node for one side. Same code, different role prompt."""
    def node(state: State):
        history = "\n".join(state["transcript"])
        text = ask_llm(
            f"You are the {side.upper()} debater. In 2 sentences, make your best new "
            f"point and rebut the last opposing argument.",
            f"Topic: {state['topic']}\nDebate so far:\n{history}",
            fallback=lambda: script[state["round"]],
        )
        print(f"[{side.upper()}] {text}")
        return {"transcript": [f"{side.upper()}: {text}"]}
    return node


def count_round(state: State):
    return {"round": state["round"] + 1}       # one full round = pro + con


def more_rounds(state: State) -> str:
    return "pro" if state["round"] < ROUNDS else "judge"


def judge(state: State):
    verdict = ask_llm(
        "You are a neutral judge. Read the debate, pick a winner (PRO or CON) and "
        "explain in 2 sentences.",
        f"Topic: {state['topic']}\n" + "\n".join(state["transcript"]),
        fallback=lambda: "PRO wins narrowly: its points (cost, hiring reach, retention) "
                         "were concrete, while CON's concerns were softer.",
    )
    return {"verdict": verdict}


graph = StateGraph(State)
graph.add_node("pro", debater("pro", PRO_SCRIPT))
graph.add_node("con", debater("con", CON_SCRIPT))
graph.add_node("count_round", count_round)
graph.add_node("judge", judge)

graph.add_edge(START, "pro")
graph.add_edge("pro", "con")
graph.add_edge("con", "count_round")
graph.add_conditional_edges("count_round", more_rounds, {"pro": "pro", "judge": "judge"})
graph.add_edge("judge", END)
app = graph.compile()

if __name__ == "__main__":
    print(app.get_graph().draw_mermaid())
    out = app.invoke({"topic": "Remote work is better than office work",
                      "transcript": [], "round": 0})
    print("\nJUDGE:", out["verdict"])
