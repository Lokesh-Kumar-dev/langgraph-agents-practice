"""
08 - HUMAN-IN-THE-LOOP  (pause, ask a person, resume)
=====================================================

WHAT IS THIS EXAMPLE FOR?
    Letting a human approve or steer something BEFORE the agent continues -
    e.g. before sending an email, spending money, deleting files. The graph
    pauses (even for days), then continues exactly where it stopped.

    Here an LLM drafts an email; the human either types "yes" or gives
    feedback ("make it friendlier"), and the LLM rewrites it.

        START -> draft (LLM) -> approval --(yes)--> send -> END
                                    |
                                    +--(feedback)--> revise (LLM) --> approval

THE 4 PIECES THAT MAKE IT WORK
    1. CHECKPOINTER (MemorySaver)
         After every step LangGraph SAVES the state; pausing is only possible
         because the paused run can be stored. MemorySaver = RAM (demos).
         Production: SqliteSaver / PostgresSaver.
    2. thread_id (in `config`)  - the "save-slot name" of a run.
    3. interrupt(payload)       - called inside a node: STOPS the graph and
         hands `payload` to the caller (appears in result["__interrupt__"]).
    4. Command(resume=value)    - calling the graph again with this resumes
         the paused run; `value` becomes the RETURN VALUE of interrupt().

    IMPORTANT DETAIL
        On resume the interrupted NODE RUNS AGAIN FROM ITS BEGINNING (this time
        interrupt() returns the answer instead of pausing). So never put side
        effects (sending emails, LLM calls you pay for) BEFORE interrupt() in
        the same node.

Needs:  export OPENAI_API_KEY=...
Run:    python 08_human_in_the_loop.py   (first give feedback, then type yes)
"""
from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import interrupt, Command
from llm_helper import ask_llm


class State(TypedDict):
    draft: str
    feedback: str
    approved: bool
    version: int


def draft(state: State):
    text = ask_llm("Write a 2-sentence email telling the team a meeting moved to 5 PM.",
                   "Write the email.",
                   fallback=lambda: "Hi team, today's meeting has moved to 5 PM. See you then.")
    return {"draft": text, "version": 1}


def approval(state: State):
    # >>> PAUSE HERE <<<  Nothing expensive happens before this line.
    answer = str(interrupt({"question": "Type 'yes' to approve, or give feedback:",
                            "draft": state["draft"]})).strip()
    if answer.lower() in ("y", "yes"):
        return {"approved": True}
    return {"approved": False, "feedback": answer}


def revise(state: State):
    text = ask_llm("Rewrite the email applying the feedback. Output only the email.",
                   f"Email:\n{state['draft']}\n\nFeedback: {state['feedback']}",
                   fallback=lambda: f"{state['draft']} (revised: {state['feedback']})")
    return {"draft": text, "version": state["version"] + 1}


def send(state: State):
    print(f"\nSENT (version {state['version']}):\n{state['draft']}")
    return {}


def after_approval(state: State) -> str:
    return "send" if state["approved"] else "revise"


graph = StateGraph(State)
graph.add_node("draft", draft)
graph.add_node("approval", approval)
graph.add_node("revise", revise)
graph.add_node("send", send)
graph.add_edge(START, "draft")
graph.add_edge("draft", "approval")
graph.add_conditional_edges("approval", after_approval, {"send": "send", "revise": "revise"})
graph.add_edge("revise", "approval")
graph.add_edge("send", END)

app = graph.compile(checkpointer=MemorySaver())      # checkpointer is REQUIRED for interrupt()

if __name__ == "__main__":
    config = {"configurable": {"thread_id": "demo-1"}}      # the save-slot
    result = app.invoke({"approved": False, "feedback": ""}, config)   # runs until interrupt()

    while "__interrupt__" in result:                         # graph is paused
        info = result["__interrupt__"][0].value
        print(f"\nDRAFT:\n{info['draft']}\n\n{info['question']}")
        human = input("> ")
        result = app.invoke(Command(resume=human), config)   # resume the SAME thread
