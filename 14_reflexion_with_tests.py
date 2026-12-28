"""
14 - REFLEXION AGENT  (learn from real feedback + verbal memory)
================================================================

AGENT TYPE: Actor + Evaluator + Self-reflection, with MEMORY of past failures.
            Also called a "self-healing code agent" when the task is code.

        START -> actor -> evaluator --(tests pass / max tries)--> END
                   ^           |
                   |        (fail)
                   |           v
                   +------ reflector

THE IDEA (paper: "Reflexion")
    1. ACTOR     tries to solve the task (here: write a Python function).
    2. EVALUATOR checks the result against REAL, OBJECTIVE feedback - here we
                 actually RUN unit tests in a subprocess. (Not the LLM's
                 opinion: that is what separates Reflexion from example 13.)
    3. REFLECTOR turns the failure into a short lesson in words:
                 "I forgot to ignore uppercase letters."
    4. The lesson is stored in MEMORY (`reflections`, reducer operator.add)
       and shown to the actor on the next attempt, so it doesn't repeat the
       same mistake.

WHEN TO USE
    Anything with an automatic checker: code + unit tests, SQL + a test
    database, math + a calculator, data pipelines + validation.

SAFETY NOTE
    The code written by an LLM is run in a SEPARATE PROCESS with a 5 second
    timeout. For real products use a proper sandbox (Docker, gVisor, E2B...).

Needs:  export OPENAI_API_KEY=...      Run:  python 14_reflexion_with_tests.py
"""
import operator
import subprocess
import sys
from typing import Annotated, TypedDict
from langgraph.graph import StateGraph, START, END
from llm_helper import ask_llm, strip_code_fences

MAX_ATTEMPTS = 4

# The objective feedback source. Messages tell the failure reason clearly.
TESTS = '''
assert is_palindrome("racecar") is True, "failed on 'racecar'"
assert is_palindrome("hello") is False, "failed on 'hello'"
assert is_palindrome("Racecar") is True, "failed on 'Racecar' (uppercase must be ignored)"
assert is_palindrome("A man, a plan, a canal: Panama") is True, "failed on 'A man, a plan, a canal: Panama' (ignore spaces and punctuation)"
print("ALL TESTS PASSED")
'''

# Scripted attempts: each is better than the last (what a learning LLM would do).
ATTEMPTS = [
    "def is_palindrome(s):\n    return s == s[::-1]\n",
    "def is_palindrome(s):\n    s = s.lower()\n    return s == s[::-1]\n",
    "def is_palindrome(s):\n    s = ''.join(c.lower() for c in s if c.isalnum())\n    return s == s[::-1]\n",
]


class State(TypedDict):
    task: str
    code: str
    result: str
    passed: bool
    reflections: Annotated[list[str], operator.add]     # MEMORY of lessons
    attempts: int


def actor(state: State):
    lessons = "\n".join(f"- {r}" for r in state["reflections"]) or "(none yet)"
    text = ask_llm(
        "You write Python. Output ONLY the function code. Learn from the lessons.",
        f"Task: {state['task']}\nLessons from earlier failed attempts:\n{lessons}",
        fallback=lambda: ATTEMPTS[min(len(state["reflections"]), len(ATTEMPTS) - 1)],
    )
    code = strip_code_fences(text)
    n = state["attempts"] + 1
    print(f"\n[actor] attempt {n}:\n{code}")
    return {"code": code, "attempts": n}


def evaluator(state: State):
    """Run the code + tests in a separate process: REAL feedback."""
    try:
        proc = subprocess.run([sys.executable, "-c", state["code"] + "\n" + TESTS],
                              capture_output=True, text=True, timeout=5)
        passed = "ALL TESTS PASSED" in proc.stdout
        result = proc.stdout.strip() if passed else (proc.stderr.strip().splitlines() or ["error"])[-1]
    except subprocess.TimeoutExpired:
        passed, result = False, "TimeoutError: code ran longer than 5 seconds"
    print(f"[evaluator] {'PASS' if passed else 'FAIL'}: {result}")
    return {"passed": passed, "result": result}


def reflector(state: State):
    """Turn the raw error into a lesson the actor can use next time."""
    lesson = ask_llm(
        "In 1-2 sentences explain why this code failed and what to do differently.",
        f"Code:\n{state['code']}\nTest output:\n{state['result']}",
        fallback=lambda: f"Last attempt failed: {state['result']}. Handle that case next time.",
    )
    print(f"[reflector] lesson stored: {lesson}")
    return {"reflections": [lesson]}


def after_eval(state: State) -> str:
    if state["passed"] or state["attempts"] >= MAX_ATTEMPTS:
        return "done"
    return "reflect"


graph = StateGraph(State)
graph.add_node("actor", actor)
graph.add_node("evaluator", evaluator)
graph.add_node("reflector", reflector)
graph.add_edge(START, "actor")
graph.add_edge("actor", "evaluator")
graph.add_conditional_edges("evaluator", after_eval, {"reflect": "reflector", "done": END})
graph.add_edge("reflector", "actor")
app = graph.compile()

if __name__ == "__main__":
    print(app.get_graph().draw_mermaid())
    out = app.invoke({"task": "Write is_palindrome(s) that returns True/False.",
                      "code": "", "result": "", "passed": False,
                      "reflections": [], "attempts": 0})
    print(f"\nFINISHED after {out['attempts']} attempts. Passed: {out['passed']}")
    print("Lessons learned:", *out["reflections"], sep="\n  - ")
