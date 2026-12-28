# LangGraph: Every Major Agent Pattern, One Runnable File Each

Setup: `pip install -r requirements.txt`, then `python 01_sequential.py`, etc.
Every file prints a Mermaid diagram (paste into https://mermaid.live) and has a big
header explaining what it is for, why, and when to use it.

**Everything is LangGraph + OpenAI.**
```
export OPENAI_API_KEY="sk-..."      # Windows PowerShell: $env:OPENAI_API_KEY="sk-..."
export OPENAI_MODEL="gpt-4o-mini"   # optional (default); any chat model your key can use
```
LLM calls go through `llm_helper.py`: `ask_llm` (text), `ask_structured` (Pydantic output
for routing decisions) and `get_chat_model` (for tool-calling agents). Without a key the
files still run in a clearly labelled OFFLINE DEMO mode with scripted answers; every run
prints which mode it is in. The graph is identical in both modes.

---------------------------------------------------------------------------------------
## Part 1 - Graph building blocks (learn the mechanics)
| # | File | You learn |
|---|------|-----------|
| 01 | 01_sequential.py | State, nodes, edges, START/END |
| 02 | 02_fan_out_fan_in.py | Parallel branches, **reducers** (with a demo of what breaks without one) |
| 03 | 03_conditional_routing.py | Routers, `add_conditional_edges` |
| 04 | 04_loop_retry.py | Cycles and loop guards |
| 05 | 05_orchestrator_workers.py | `Send`: dynamic number of parallel workers |
| 06 | 06_subgraphs.py | Graphs inside graphs |
| 07 | 07_tools_agent.py | Hand-built tool loop, `ToolNode`, `MessagesState` |
| 08 | 08_human_in_the_loop.py | `interrupt`, checkpointer, resume |
| 09 | 09_mcp_tools.py (+ mcp_math_server.py) | Tools from an MCP server |
| 10 | 10_supervisor_agents.py | `Command(goto, update)` |

## Part 2 - Agent types (learn the architectures)
| # | File | Agent type | One-line idea |
|---|------|-----------|---------------|
| 11 | 11_react_prebuilt.py | **ReAct / tool-calling agent** | Think -> call tool -> observe -> repeat. One line with `create_agent`. |
| 12 | 12_plan_and_execute.py | **Plan-and-Execute** (+ re-planner) | Write the whole plan first, execute step by step, adjust. |
| 13 | 13_reflection_agent.py | **Reflection / evaluator-optimizer** | Generator + critic loop; critique history feeds back. |
| 14 | 14_reflexion_with_tests.py | **Reflexion / self-healing code agent** | Real test results -> written lessons -> memory -> better retry. |
| 15 | 15_prompt_chain_gate.py | **Prompt chaining with gates** (workflow) | Fixed pipeline of LLM steps with Python checks between. |
| 16 | 16_agentic_rag.py | **Agentic / Corrective RAG** | Decide to retrieve, grade docs, rewrite query, check grounding, or say "I don't know". |
| 17 | 17_swarm_handoff.py | **Swarm / handoff network** | No boss: agents hand the task to each other. |
| 18 | 18_hierarchical_teams.py | **Hierarchical multi-agent** | Supervisor of supervisors; each team is a subgraph. |
| 19 | 19_multi_agent_debate.py | **Debate / adversarial agents** | Pro vs Con rounds, neutral judge. |
| 20 | 20_tree_of_thoughts.py | **Tree-of-Thoughts / search agent** | Expand several ideas in parallel, score, keep the best (beam search). |
| 21 | 21_memory_agent.py | **Agent with memory** | Short-term (checkpointer) + long-term (store) across threads/users. |
| 22 | 22_streaming_and_time_travel.py | (debugging tools) | Stream modes, state history, replay from a checkpoint. |

Already covered in Part 1, same patterns under their agent-design names:
- **Router agent** -> 03 | **Parallelization** -> 02 | **Orchestrator-workers / map-reduce** -> 05
- **Supervisor multi-agent** -> 10 | **Human-in-the-loop agent** -> 08 | **MCP tool agent** -> 09

## Which one should I choose? (decision guide for students)
| Situation | Pattern |
|-----------|---------|
| Steps known in advance | Workflow: prompt chain (15), routing (03), parallel (02) |
| Unknown steps, a few tools | ReAct (07/11) |
| Long task that needs structure | Plan-and-Execute (12) |
| Quality matters, can self-check | Reflection (13); with real checks, Reflexion (14) |
| Answers must come from your documents | Agentic RAG (16) |
| Many specialised roles | Supervisor (10), swarm (17) or hierarchical teams (18) |
| Puzzles / multiple possible approaches | Tree of thoughts (20) |
| Needs a person's approval | Human-in-the-loop (08) |
| Must remember users | Memory (21) |

## Variants not included (same graph ideas, quick to build once you know the above)
- **ReWOO / LLMCompiler**: plan with placeholders (`#E1`, `#E2`) and run independent tool calls in parallel (12 + 02).
- **LATS**: tree-of-thoughts with Monte-Carlo tree search and reflection (20 + 14).
- **Self-RAG / Adaptive RAG**: more routing choices on top of 16.

## Reducers in one minute (details in 02_fan_out_fan_in.py)
A reducer is `reducer(old, new) -> merged`, attached to a state key with `Annotated[type, reducer]`.
Without one, a node's value OVERWRITES the old value and parallel writes to one key raise an error.
With one (`operator.add`, `add_messages`, or your own) writes are MERGED.
Used in: 02 (facts), 05 (results), 07/09/11 (messages), 12 (past_steps), 13 (critiques),
14 (reflections), 17/19 (log/transcript), 20 (candidates).
