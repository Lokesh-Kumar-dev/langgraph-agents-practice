"""
09 - MCP TOOLS  (tools that live in a separate server)
======================================================

WHAT IS THIS EXAMPLE FOR?
    Using tools you did NOT write inside your agent's code. With MCP (Model
    Context Protocol) a tool provider (GitHub, Slack, a database, your own
    company API...) runs as an MCP SERVER. Your agent is an MCP CLIENT that
    discovers the server's tools at startup and uses them.

        [ our graph ]  <--- MCP (stdio) --->  [ mcp_math_server.py ]
          agent/tools                           add(), multiply()

WHY IT MATTERS
    - One standard: write the integration once, any agent can use it.
    - Tools are DISCOVERED (client.get_tools()), not hard-coded.
    - Swap math for GitHub or Postgres by changing ONE config entry; the graph
      below stays exactly the same as example 07.

COMPARE WITH EXAMPLE 07
    The graph (agent <-> ToolNode loop) is identical. Only the SOURCE of the
    tools changed:   07: @tool functions in this file
                     09: tools fetched from an MCP server

MultiServerMCPClient
    Takes a dict of {server_name: connection_config}. "stdio" means: start
    this command as a subprocess and talk over its stdin/stdout. You can list
    many servers; their tools are merged into one list. (Remote servers use
    "transport": "streamable_http" with a "url".)

WHY ASYNC?
    MCP calls are network/process I/O, and the adapter's tools are async. So
    we use `async def`, `await`, and `app.ainvoke()` instead of `invoke()`.

Install:  pip install langchain-mcp-adapters mcp
Run:      python 09_mcp_tools.py
"""
import asyncio
import os
import sys
from langchain_core.messages import AIMessage, ToolMessage
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.graph import StateGraph, START, MessagesState
from langgraph.prebuilt import ToolNode, tools_condition
from llm_helper import get_chat_model

SERVER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mcp_math_server.py")


async def main():
    # 1) Describe how to reach the MCP server(s).
    client = MultiServerMCPClient(
        {"math": {"command": sys.executable, "args": [SERVER], "transport": "stdio"}}
    )

    # 2) DISCOVER tools. Returns ordinary LangChain tools, so they plug into
    #    ToolNode exactly like the @tool functions of example 07.
    tools = await client.get_tools()
    print("Tools found on MCP server:", [t.name for t in tools])

    # 3) The agent node: real OpenAI if OPENAI_API_KEY is set, else a scripted stand-in.
    def fake_llm(state: MessagesState):
        last = state["messages"][-1]
        if isinstance(last, ToolMessage):
            # MCP results arrive as content blocks; pull out the plain text.
            content = last.content
            text = content[0]["text"] if isinstance(content, list) else content
            return {"messages": [AIMessage(content=f"Result: {text}")]}
        call = {"name": "multiply", "args": {"a": 6, "b": 7}, "id": "c1"}
        return {"messages": [AIMessage(content="", tool_calls=[call])]}

    model = get_chat_model()
    if model is not None:                      # real OpenAI model with the MCP tools attached
        llm = model.bind_tools(tools)

        async def agent(state: MessagesState):
            return {"messages": [await llm.ainvoke(state["messages"])]}
    else:                                      # offline demo
        agent = fake_llm

    # 4) Same graph as example 07.
    graph = StateGraph(MessagesState)
    graph.add_node("agent", agent)
    graph.add_node("tools", ToolNode(tools))
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", tools_condition)
    graph.add_edge("tools", "agent")
    app = graph.compile()

    out = await app.ainvoke({"messages": [("user", "What is 6 times 7?")]})
    for m in out["messages"]:
        print(f"  {type(m).__name__:13}: {m.content} {getattr(m, 'tool_calls', '') or ''}")


if __name__ == "__main__":
    asyncio.run(main())
