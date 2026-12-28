"""
07 - TOOL-CALLING AGENT  (the classic "ReAct" loop)
===================================================

WHAT IS THIS EXAMPLE FOR?
    Giving an LLM the ability to DO things (calculate, search, query a
    database) instead of only chatting. This graph is the core of almost every
    AI agent.

        START -> agent --(asks for a tool)--> tools --+
                   ^                                  |
                   +----------------------------------+
                   |
                   +--(final answer)--> END

THE IDEAS
    TOOL
        A normal Python function decorated with @tool. The decorator reads
        the function NAME, its TYPE HINTS and its DOCSTRING and turns them into
        a description the LLM can read. => Write clear docstrings; the LLM
        uses them to decide when to call the tool.

    HOW AN LLM "CALLS" A TOOL
        The LLM never runs code. It returns a message containing
        `tool_calls=[{"name": "calculator", "args": {...}}]` which means
        "please run this for me". Our graph runs it and reports back.

    THE LOOP
        1. agent node : LLM reads the messages. Either answers (-> END) or
                        requests a tool.
        2. ToolNode   : prebuilt node. Runs every requested tool call and
                        appends a ToolMessage with the result.
        3. back to agent : the LLM now sees the result and can answer, or
                        request another tool.

    tools_condition
        Prebuilt router: if the last AI message has tool_calls -> "tools",
        otherwise -> END.

    MessagesState  (and another REDUCER!)
        A prebuilt state with one key, `messages`, whose reducer is
        `add_messages`. Instead of overwriting, it APPENDS new messages to the
        history (and replaces a message if the ID matches). This is why the
        conversation grows: Human -> AI(tool call) -> Tool -> AI(answer).

THE LLM
    With OPENAI_API_KEY set, the agent node is a real OpenAI model with the
    tools attached (`ChatOpenAI(...).bind_tools(TOOLS)`). Without a key, a
    scripted `fake_llm` is used so the mechanics can still be seen offline.
    The GRAPH CODE IS THE SAME either way - only the agent node differs.

Run:  python 07_tools_agent.py
"""
import re
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.graph import StateGraph, START, MessagesState
from langgraph.prebuilt import ToolNode, tools_condition
from llm_helper import get_chat_model


# ---------------------------------------------------------------------------
# TOOLS: ordinary functions. Docstrings are NOT just comments here - the LLM
# reads them to understand what each tool does.
# ---------------------------------------------------------------------------
@tool
def calculator(expression: str) -> str:
    """Evaluate a simple math expression like '12 * 7'."""
    if not re.fullmatch(r"[\d\s+\-*/().]+", expression):    # safety check
        return "invalid expression"
    return str(eval(expression, {"__builtins__": {}}))


@tool
def get_weather(city: str) -> str:
    """Get the current weather for a city."""
    fake_data = {"bengaluru": "26C, light rain", "delhi": "34C, sunny"}
    return fake_data.get(city.lower(), "no data")


TOOLS = [calculator, get_weather]


# ---------------------------------------------------------------------------
# THE AGENT NODE (the "brain")
# ---------------------------------------------------------------------------
def fake_llm(state: MessagesState):
    """Scripted stand-in for an LLM: first asks for a tool, then answers."""
    last = state["messages"][-1]

    if isinstance(last, ToolMessage):           # a tool result just arrived
        return {"messages": [AIMessage(content=f"The answer is: {last.content}")]}

    # Otherwise this is the user's question: request a tool.
    q = last.content
    m = re.search(r"\d+\s*[-+*/]\s*\d+", q)
    if m:
        call = {"name": "calculator", "args": {"expression": m.group(0)}, "id": "call_1"}
    else:
        call = {"name": "get_weather", "args": {"city": q.split()[-1].strip("?")}, "id": "call_1"}
    # content is empty: the message only carries the tool request.
    return {"messages": [AIMessage(content="", tool_calls=[call])]}


_model = get_chat_model()
if _model is not None:
    # bind_tools tells OpenAI which tools exist (name + docstring + argument types).
    _llm = _model.bind_tools(TOOLS)

    def agent(state: MessagesState):
        # Returning a message list -> add_messages reducer APPENDS it.
        return {"messages": [_llm.invoke(state["messages"])]}
else:
    agent = fake_llm


# ---------------------------------------------------------------------------
# THE GRAPH
# ---------------------------------------------------------------------------
graph = StateGraph(MessagesState)
graph.add_node("agent", agent)
graph.add_node("tools", ToolNode(TOOLS))        # runs whatever tools were requested

graph.add_edge(START, "agent")
graph.add_conditional_edges("agent", tools_condition)   # "tools" or END
graph.add_edge("tools", "agent")                        # the loop-back
app = graph.compile()

if __name__ == "__main__":
    print(app.get_graph().draw_mermaid())
    for q in ["What is 12 * 7", "What is the weather in Bengaluru?"]:
        print(f"\nQ: {q}")
        for m in app.invoke({"messages": [("user", q)]})["messages"]:
            extra = f" tool_calls={m.tool_calls}" if getattr(m, "tool_calls", None) else ""
            print(f"  {type(m).__name__:13}: {m.content}{extra}")
