"""LangGraph agent. OWNERS: agent team.

CONTRACT with main.py (do not change the shape of the return value):

    run_agent(question: str) -> {
        "answer": str,          # final response, based only on tool results
        "iterations": int,      # how many loop iterations were used (max 5)
        "log": [                # one entry per iteration
            {"iteration": 1, "action": "predict_pm25",
             "tool_input": {...}, "tool_output": {...}},
        ],
    }

TODO:
  - State: messages, tool results, iteration counter
  - LLM node, tool node, conditional edges (continue / finish)
  - stop after MAX_ITERATIONS and say what is found / unresolved
  - handle invalid input and tool errors without crashing
"""
from agent.tools import TOOLS  # noqa: F401  (the agent will use these)

MAX_ITERATIONS = 5


def run_agent(question: str) -> dict:
    """STUB. Replace with the real LangGraph agent."""
    return {
        "answer": "Agent not implemented yet. (stub)",
        "iterations": 0,
        "log": [],
    }
