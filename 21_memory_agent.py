"""
21 - AGENT WITH MEMORY  (short-term + long-term)
================================================

AGENT TYPE: Personalised assistant that REMEMBERS.

TWO KINDS OF MEMORY IN LANGGRAPH
    SHORT-TERM  = the conversation of ONE thread.
        Stored by the CHECKPOINTER (MemorySaver) under a `thread_id`.
        New thread_id -> blank slate. (Same mechanism as example 08.)

    LONG-TERM   = facts that survive across threads/sessions.
        Stored in a STORE (InMemoryStore here; Postgres/Redis in production)
        under a "namespace" such as ("memories", user_id) - like folders.
        API:  store.put(namespace, key, value)
              store.search(namespace)   -> list of saved items

HOW A NODE GETS THEM
    * `config`  : the node signature `def chat(state, config, *, store)` makes
                  LangGraph pass the run config (so we can read user_id)...
    * `store`   : ...and the store you gave to compile(store=...).

DEMO
    thread t1 (Asha): "my name is Asha and I like chess"   -> saved to store
    thread t2 (Asha): "what is my name?"  -> NEW conversation, still knows
    thread t3 (Ben) : "what is my name?"  -> different user, knows nothing

Needs:  export OPENAI_API_KEY=...      Run:  python 21_memory_agent.py
"""
import re
import uuid
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import StateGraph, START, END, MessagesState
from langgraph.store.base import BaseStore
from langgraph.store.memory import InMemoryStore
from llm_helper import ask_llm


def extract_fact(text: str):
    """Find a personal fact worth remembering. (LLM version: 'extract facts'.)"""
    def simulate():
        facts = []
        if m := re.search(r"my name is (\w+)", text, re.I):
            facts.append(f"name: {m.group(1)}")
        if m := re.search(r"i (?:like|love) ([\w ]+?)(?:[.!?]|$)", text, re.I):
            facts.append(f"likes: {m.group(1)}")
        return "\n".join(facts) or "NONE"
    out = ask_llm("Extract personal facts about the user, one 'key: value' per line. Reply NONE if none.",
                  text, fallback=simulate)
    return [] if out.strip().upper() == "NONE" else [l for l in out.splitlines() if l.strip()]


def chat(state: MessagesState, config: RunnableConfig, *, store: BaseStore):
    user_id = config["configurable"]["user_id"]
    namespace = ("memories", user_id)                    # per-user "folder"
    text = state["messages"][-1].content

    # 1) WRITE: save any new facts to the long-term store
    for fact in extract_fact(text):
        store.put(namespace, str(uuid.uuid4()), {"fact": fact})

    # 2) READ: load everything we know about this user
    memories = [item.value["fact"] for item in store.search(namespace)]

    # 3) ANSWER using memory
    def simulate():
        t = text.lower()
        if "my name" in t and "?" in t:
            name = next((m.split(": ")[1] for m in memories if m.startswith("name")), None)
            return f"Your name is {name}." if name else "I don't know your name yet."
        if "what do i like" in t:
            likes = [m.split(": ")[1] for m in memories if m.startswith("likes")]
            return f"You like {', '.join(likes)}." if likes else "I don't know your interests yet."
        return "Nice to meet you! I'll remember that."
    reply = ask_llm("You are a friendly assistant. Known facts about the user:\n" + "\n".join(memories),
                    text, fallback=simulate)
    return {"messages": [AIMessage(content=reply)]}


graph = StateGraph(MessagesState)
graph.add_node("chat", chat)
graph.add_edge(START, "chat")

store = InMemoryStore()                                  # long-term memory
app = graph.compile(checkpointer=MemorySaver(), store=store)   # + short-term memory


def say(text, thread, user):
    cfg = {"configurable": {"thread_id": thread, "user_id": user}}
    out = app.invoke({"messages": [("user", text)]}, cfg)
    print(f"[{user}/{thread}] {text}\n      -> {out['messages'][-1].content}")
    return out


if __name__ == "__main__":
    say("Hi, my name is Asha and I like chess.", thread="t1", user="asha")
    out = say("What do I like?", thread="t1", user="asha")
    print(f"      (short-term: thread t1 holds {len(out['messages'])} messages)")
    say("What is my name?", thread="t2", user="asha")      # NEW thread, same user
    say("What is my name?", thread="t3", user="ben")       # different user
    print("\nLong-term store for asha:", [i.value for i in store.search(("memories", "asha"))])
