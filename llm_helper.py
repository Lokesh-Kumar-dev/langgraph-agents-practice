"""
llm_helper.py - the OpenAI connection shared by ALL examples
============================================================

SETUP (once):
    pip install -r requirements.txt
    export OPENAI_API_KEY="sk-..."            # Windows PowerShell: $env:OPENAI_API_KEY="sk-..."
    export OPENAI_MODEL="gpt-4o-mini"         # optional; this is the default

WHAT THIS FILE GIVES THE EXAMPLES
    get_chat_model()  -> a LangChain ChatOpenAI model (used for tool-calling
                         agents, which need `.bind_tools`)
    ask_llm(system, user, fallback)
                      -> plain text answer from the model
    ask_structured(system, user, SchemaClass, fallback)
                      -> the model's answer as a validated Pydantic object
                         (perfect for routing decisions: no string parsing!)

HOW LLMs FIT INTO LANGGRAPH
    The GRAPH is the agent's control flow (what runs, in which order, when to
    loop, when to stop). An LLM is just a component you call INSIDE a node:

        def my_node(state):
            answer = ask_llm("You are a ...", state["question"], fallback=...)
            return {"answer": answer}

OFFLINE DEMO MODE
    If OPENAI_API_KEY is NOT set, `fallback()` is used instead of calling
    OpenAI, so every file still runs (useful for a first look or a classroom
    without keys). A banner at the top of each run tells you which mode you are
    in. For the real thing - and for the lesson - set the key.
"""
import os
import re

MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
_model = None


def llm_enabled() -> bool:
    return bool(os.getenv("OPENAI_API_KEY"))


print(f"[LLM mode] OpenAI ({MODEL})" if llm_enabled()
      else "[LLM mode] OFFLINE DEMO - set OPENAI_API_KEY to use the real OpenAI model")


def get_chat_model(temperature: float = 0):
    """Return a ChatOpenAI model, or None in offline demo mode."""
    global _model
    if not llm_enabled():
        return None
    if _model is None:
        from langchain_openai import ChatOpenAI
        _model = ChatOpenAI(model=MODEL, temperature=temperature)
    return _model


def ask_llm(system: str, user: str, fallback) -> str:
    """Plain-text LLM call. `fallback` is a zero-argument function used offline."""
    model = get_chat_model()
    if model is None:
        return fallback()
    from langchain_core.messages import HumanMessage, SystemMessage
    return model.invoke([SystemMessage(content=system), HumanMessage(content=user)]).content.strip()


def ask_structured(system: str, user: str, schema, fallback):
    """LLM call that returns an instance of a Pydantic `schema` (structured output).
    Use it whenever the graph must make a DECISION based on the model's answer."""
    model = get_chat_model()
    if model is None:
        return fallback()
    from langchain_core.messages import HumanMessage, SystemMessage
    return model.with_structured_output(schema).invoke(
        [SystemMessage(content=system), HumanMessage(content=user)])


def parse_lines(text: str) -> list[str]:
    """'1. foo\\n- bar' -> ['foo', 'bar']  (LLMs love bullets and numbering)."""
    lines = []
    for line in text.splitlines():
        line = re.sub(r"^\s*(?:[-*\u2022]|\d+[.)])\s*", "", line).strip()
        if line:
            lines.append(line)
    return lines


def strip_code_fences(text: str) -> str:
    """Pull code out of a ```python ... ``` block if the LLM added one."""
    m = re.search(r"```(?:python)?\n(.*?)```", text, re.S)
    return m.group(1) if m else text
