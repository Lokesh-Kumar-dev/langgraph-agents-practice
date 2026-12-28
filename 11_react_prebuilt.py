"""
11 - THE PREBUILT ReAct AGENT  (one line instead of a hand-built graph)
=======================================================================

AGENT TYPE: ReAct  =  "Reason + Act"   (a.k.a. tool-calling agent,
            "autonomous agent")

WHAT IS IT?
    The LLM runs in a loop: THINK about what to do -> ACT (call a tool) ->
    OBSERVE the result -> think again ... until it can answer. The model
    itself decides which tools to use, in which order, and when to stop.

WHEN TO USE IT
    + Open-ended tasks where you can't predict the steps in advance
    + A handful of tools (search, calculator, database, APIs)
    - Can be slow/expensive on long tasks (it re-reads the whole history each
      loop) and less predictable than a fixed workflow.

THIS FILE vs EXAMPLE 07
    Example 07 built this loop BY HAND (agent node + ToolNode + conditional
    edge) so you could see how it works. Because it is so common, LangChain
    ships it as a ready-made function: `create_agent(model, tools=[...])`.
    It returns a normal compiled LangGraph graph - same .invoke(), same
    .get_graph(), same checkpointers, same streaming.

    (Older tutorials import `create_react_agent` from langgraph.prebuilt.
     That name is deprecated in LangGraph 1.x; `create_agent` replaces it.)

THE MODEL
    With OPENAI_API_KEY set, the agent runs on a real OpenAI model
    (ChatOpenAI via llm_helper.get_chat_model). Without a key a scripted fake
    model is used so the graph can still be seen working offline.

Needs:  export OPENAI_API_KEY=...      Run:  python 11_react_prebuilt.py
"""
from langchain.agents import create_agent
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage
from langchain_core.tools import tool
from llm_helper import get_chat_model


@tool
def multiply(a: int, b: int) -> int:
    """Multiply two integers."""
    return a * b


@tool
def get_word_length(word: str) -> int:
    """Return the number of letters in a word."""
    return len(word)


class ScriptedModel(FakeMessagesListChatModel):
    """A fake chat model that replays a script. `create_agent` calls
    model.bind_tools(...) so we make that a no-op."""
    def bind_tools(self, tools, **kwargs):
        return self


# Script = what a real LLM might do: ask for a tool, then give the answer.
# (Only used offline; with OPENAI_API_KEY the real model decides by itself.)
offline_model = ScriptedModel(responses=[
    AIMessage(content="", tool_calls=[
        {"name": "get_word_length", "args": {"word": "LangGraph"}, "id": "call_1"}]),
    AIMessage(content="", tool_calls=[
        {"name": "multiply", "args": {"a": 9, "b": 3}, "id": "call_2"}]),
    AIMessage(content="LangGraph has 9 letters, and 9 x 3 = 27."),
])

model = get_chat_model() or offline_model

# ONE LINE builds the whole agent graph (agent node <-> tools node loop).
app = create_agent(model, tools=[multiply, get_word_length],
                   system_prompt="You are a helpful assistant. Use tools for any math.")

if __name__ == "__main__":
    print(app.get_graph().draw_mermaid())
    result = app.invoke({"messages": [("user", "How many letters in LangGraph, times 3?")]})
    for m in result["messages"]:
        calls = f"  tool_calls={[c['name'] for c in m.tool_calls]}" if getattr(m, "tool_calls", None) else ""
        print(f"{type(m).__name__:13}: {m.content}{calls}")
