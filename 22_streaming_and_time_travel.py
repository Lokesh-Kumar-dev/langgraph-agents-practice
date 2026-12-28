"""
22 - STREAMING, STATE INSPECTION & TIME TRAVEL  (debugging any agent)
=====================================================================

NOT A NEW AGENT TYPE - tools you will use with ALL of them.

STREAMING  app.stream(input, stream_mode=...)
    Instead of waiting for the final answer, get events while the graph runs:
      "updates" : only what EACH NODE returned (great to see who did what)
      "values"  : the FULL state after every step
      "messages": LLM tokens as they are generated (needs a real chat model)
    Streaming makes chat UIs feel fast and helps you watch an agent think.

CHECKPOINTS  (need a checkpointer, as in example 08)
    After every step LangGraph saves a snapshot of the state.
      app.get_state(config)          -> the latest snapshot
      app.get_state_history(config)  -> ALL snapshots, newest first

TIME TRAVEL
    Pick an OLD snapshot and run again from it: app.invoke(None, old.config).
    Everything after that point is re-executed. Use it to debug ("what if the
    agent had seen X?"), to retry from a failed step, or to fork an alternative.

Needs:  export OPENAI_API_KEY=...      Run:  python 22_streaming_and_time_travel.py
"""
from typing import TypedDict
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import StateGraph, START, END, MessagesState
from llm_helper import get_chat_model


class State(TypedDict):
    text: str
    word_count: int
    summary: str


def clean(state: State):
    return {"text": " ".join(state["text"].split())}


def count(state: State):
    print("      (count node is running)")
    return {"word_count": len(state["text"].split())}


def summarize(state: State):
    return {"summary": f"{state['word_count']} words"}


graph = StateGraph(State)
graph.add_node("clean", clean)
graph.add_node("count", count)
graph.add_node("summarize", summarize)
graph.add_edge(START, "clean")
graph.add_edge("clean", "count")
graph.add_edge("count", "summarize")
graph.add_edge("summarize", END)
app = graph.compile(checkpointer=MemorySaver())

def stream_llm_tokens():
    """stream_mode='messages': see OpenAI tokens as they are generated.
    LangGraph captures tokens from any LLM call made inside a node."""
    model = get_chat_model()

    def chat(state: MessagesState):
        return {"messages": [model.invoke(state["messages"])]}

    g = StateGraph(MessagesState)
    g.add_node("chat", chat)
    g.add_edge(START, "chat")
    chat_app = g.compile()
    for chunk, meta in chat_app.stream({"messages": [("user", "Explain LangGraph in 15 words.")]},
                                       stream_mode="messages"):
        print(chunk.content, end="", flush=True)
    print()


if __name__ == "__main__":
    data = {"text": "  streaming   shows   each   step  "}

    print("1) stream_mode='updates'  (what each node returned)")
    for event in app.stream(data, {"configurable": {"thread_id": "a"}}, stream_mode="updates"):
        print("  ", event)

    print("\n2) stream_mode='values'   (full state after each step)")
    for state in app.stream(data, {"configurable": {"thread_id": "b"}}, stream_mode="values"):
        print("  ", state)

    print("\n3) Checkpoint history of thread 'a' (newest first)")
    cfg = {"configurable": {"thread_id": "a"}}
    history = list(app.get_state_history(cfg))
    for snap in history:
        print(f"   next={snap.next!s:15} values={snap.values}")

    print("\n4) TIME TRAVEL: go back to the snapshot just before 'count' and re-run from there")
    before_count = next(s for s in history if s.next == ("count",))
    result = app.invoke(None, before_count.config)       # None = no new input, just resume
    print("   re-executed result:", result)

    if get_chat_model() is not None:
        print("\n5) stream_mode='messages' (live OpenAI tokens)")
        stream_llm_tokens()
