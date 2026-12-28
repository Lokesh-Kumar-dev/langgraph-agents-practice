"""
18 - HIERARCHICAL TEAMS  (supervisors of supervisors)
=====================================================

AGENT TYPE: Hierarchical multi-agent system. Each TEAM is a SUBGRAPH with its
            own supervisor and workers; a top-level supervisor manages teams.

                           top supervisor
                          /              \\
                research_team          writing_team        <- subgraphs
                 sup                     sup
                /   \\                   /    \\
          searcher  fact_checker   drafter  proofreader

WHY
    One supervisor choosing among 20 agents gets confused (long prompts, many
    choices). Grouping agents into teams keeps each decision small, mirrors a
    real organisation, and lets teams be built/tested independently.

HOW IT COMBINES EARLIER LESSONS
    * subgraphs (example 06): each team is a compiled graph used as a node
    * Command routing (example 10): every supervisor uses Command(goto=...)
    * shared state keys: parent and teams use the SAME State, so no wrapper
      functions are needed.

Needs:  export OPENAI_API_KEY=...      Run:  python 18_hierarchical_teams.py
"""
from typing import Literal, TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.types import Command


class State(TypedDict, total=False):
    topic: str
    raw_notes: str
    notes: str
    draft: str
    final: str


# ============================ RESEARCH TEAM (subgraph) =====================
def research_sup(state: State) -> Command[Literal["searcher", "fact_checker", "__end__"]]:
    if "raw_notes" not in state:
        nxt = "searcher"
    elif "notes" not in state:
        nxt = "fact_checker"
    else:
        nxt = END                                    # team finished -> back to parent
    print(f"    [research supervisor] -> {nxt}")
    return Command(goto=nxt)


def searcher(state: State) -> Command[Literal["research_sup"]]:
    print("      searcher: collecting sources")
    return Command(goto="research_sup", update={"raw_notes": f"5 sources about {state['topic']}"})


def fact_checker(state: State) -> Command[Literal["research_sup"]]:
    print("      fact_checker: verifying claims")
    return Command(goto="research_sup", update={"notes": f"verified notes ({state['raw_notes']})"})


rs = StateGraph(State)
rs.add_node("research_sup", research_sup)
rs.add_node("searcher", searcher)
rs.add_node("fact_checker", fact_checker)
rs.add_edge(START, "research_sup")
research_team = rs.compile()


# ============================ WRITING TEAM (subgraph) ======================
def writing_sup(state: State) -> Command[Literal["drafter", "proofreader", "__end__"]]:
    if "draft" not in state:
        nxt = "drafter"
    elif "final" not in state:
        nxt = "proofreader"
    else:
        nxt = END
    print(f"    [writing supervisor] -> {nxt}")
    return Command(goto=nxt)


def drafter(state: State) -> Command[Literal["writing_sup"]]:
    print("      drafter: writing first draft")
    return Command(goto="writing_sup", update={"draft": f"Draft using {state['notes']}"})


def proofreader(state: State) -> Command[Literal["writing_sup"]]:
    print("      proofreader: fixing typos")
    return Command(goto="writing_sup", update={"final": state["draft"] + " [proofread]"})


ws = StateGraph(State)
ws.add_node("writing_sup", writing_sup)
ws.add_node("drafter", drafter)
ws.add_node("proofreader", proofreader)
ws.add_edge(START, "writing_sup")
writing_team = ws.compile()


# ============================ TOP LEVEL ====================================
def top(state: State) -> Command[Literal["research_team", "writing_team", "__end__"]]:
    if "notes" not in state:
        nxt = "research_team"
    elif "final" not in state:
        nxt = "writing_team"
    else:
        nxt = END
    print(f"[TOP supervisor] -> {nxt}")
    return Command(goto=nxt)


graph = StateGraph(State)
graph.add_node("top", top)
graph.add_node("research_team", research_team)      # subgraphs as nodes
graph.add_node("writing_team", writing_team)
graph.add_edge(START, "top")
graph.add_edge("research_team", "top")              # team done -> report to boss
graph.add_edge("writing_team", "top")
app = graph.compile()

if __name__ == "__main__":
    out = app.invoke({"topic": "Quantum computing"})
    print("\nFINAL:", out["final"])
    print("\nDiagram with teams expanded:")
    print(app.get_graph(xray=True).draw_mermaid())
