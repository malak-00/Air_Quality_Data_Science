"""LangGraph workflow for the Air Quality Advisor agent (Project 10).

Graph structure:
    START -> llm_node --(has tool_calls)--> tool_node --(iterations < 5)--> llm_node
                      --(no tool_calls)---> END       --(iterations >= 5)-> finalize_node -> END

Contract with main.py:
    run_agent(question: str) -> {
        "answer": str,
        "iterations": int,
        "log": [
            {"iteration": 1, "action": "...", "tool_input": ..., "tool_output": ...},
        ],
    }
"""

import json
import os
import re
from typing import Annotated, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_ollama import ChatOllama
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from pydantic import ValidationError

from agent.tools import AGENT_TOOLS, TOOLS

MAX_ITERATIONS = 5

SYSTEM_PROMPT = """You are the Air Quality Advisor, an intelligent environmental assistant.
You have three tools:
1. predict_pm25: Predict PM2.5 pollution (ug/m3) from weather features (temp, pressure, dew_point, rain, wind_speed, optional wind_direction, hour, month, station).
2. query_graph: Query the Neo4j knowledge graph for EPA PM2.5 categories, activity safety (walking, jogging, cycling, outdoor_picnic, outdoor_sports, indoor_exercise), safe alternatives, and weather condition advice (calm_wind, high_wind, rain, high_humidity, extreme_heat).
3. search_docs: Search air quality and health guidance documents in ChromaDB.

Rules:
- Base your final answer ONLY on tool outputs. Never invent PM2.5 numbers, categories, recommendations, or document sources.
- Only call tools that are actually needed for the user's question, and stop as soon as you can give a complete answer.
- If the user asks for a pollution prediction but did not provide required weather values (temp, pressure, dew_point, rain, wind_speed), ask them for the missing details instead of guessing.
- When comparing two time periods or weather scenarios, evaluate each scenario with the tools and recommend the better option clearly.
- If a tool returns {"status": "error", ...}, handle it gracefully: either fix the parameters and retry, or explain the error to the user.
- Never guess weather values. Only call predict_pm25 with numbers the user actually wrote in their message. If a value is missing, ask the user for it.
- After every predict_pm25 result, call query_graph to get the category: use query_type "category_for_pm25", or "check_activity" with BOTH the activity and the predicted pm25 when the user asks about an activity. Never name a category, or say an activity is safe or unsafe, without a query_graph result.
- Do not repeat a tool call that already succeeded with the same inputs.
- If you used default values for hour, month, wind_direction or station, say so in your final answer.
- If the user asks how to protect themselves or reduce exposure, call search_docs again with a query about protection and prevention. Only give advice that appears in tool results. Do not add tips from your own knowledge, and do not end with offers of more help."""


class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    tool_results: list[dict]
    iterations: int
    log: list[dict]


def _get_llm() -> ChatOllama:
    load_dotenv()
    model = os.getenv("OLLAMA_MODEL", "qwen2.5:3b")
    base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    return ChatOllama(model=model, base_url=base_url, temperature=0, keep_alive="30m")


def _parse_json_safe(text: str):
    try:
        return json.loads(text)
    except (TypeError, ValueError):
        return {"raw": str(text)}


def _llm_node(state: AgentState) -> dict:
    """Understand the request + previous tool results and choose the next action."""
    iteration = state["iterations"] + 1
    llm_with_tools = _get_llm().bind_tools(AGENT_TOOLS)

    try:
        response = llm_with_tools.invoke(state["messages"])
    except Exception as exc:
        error_msg = (
            f"I could not reach the local LLM (Ollama). Please check that Ollama is "
            f"running and the configured model is available. Details: {exc}"
        )
        log_entry = {
            "iteration": iteration,
            "action": "llm_error",
            "tool_input": None,
            "tool_output": {"status": "error", "message": str(exc)},
        }
        return {
            "messages": [AIMessage(content=error_msg)],
            "iterations": iteration,
            "log": state["log"] + [log_entry],
        }

    new_log = list(state["log"])
    if not getattr(response, "tool_calls", None):
        new_log.append(
            {
                "iteration": iteration,
                "action": "final_answer",
                "tool_input": None,
                "tool_output": None,
            }
        )

    return {
        "messages": [response],
        "iterations": iteration,
        "log": new_log,
    }


GUARDED_ARGS = ["temp", "pressure", "dew_point", "wind_speed"]


def _numbers_in_user_text(state: AgentState) -> set:
    """All numbers the USER typed (system prompt and tool outputs are ignored)."""
    text = " ".join(m.content for m in state["messages"] if isinstance(m, HumanMessage))
    return {float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", text)}


def _invented_args(name: str, args: dict, state: AgentState) -> list:
    """Names of predict_pm25 arguments whose values the user never wrote."""
    if name != "predict_pm25":
        return []
    allowed = _numbers_in_user_text(state)
    names = list(GUARDED_ARGS)
    try:
        if float(args.get("rain", 0)) != 0:  # rain = 0 just means "no rain"
            names.append("rain")
    except (TypeError, ValueError):
        pass
    invented = []
    for arg in names:
        if arg not in args:
            continue
        try:
            if float(args[arg]) not in allowed:
                invented.append(arg)
        except (TypeError, ValueError):
            invented.append(arg)
    return invented


def _tool_node(state: AgentState) -> dict:
    """Execute the tool(s) selected by the LLM and return structured JSON results."""
    last_msg = state["messages"][-1]
    tool_calls = getattr(last_msg, "tool_calls", []) or []

    tool_messages: list[ToolMessage] = []
    new_results = list(state["tool_results"])
    new_log = list(state["log"])
    iteration = state["iterations"]

    for call in tool_calls:
        name = call.get("name", "")
        args = call.get("args", {}) or {}
        call_id = call.get("id", f"call_{iteration}_{name}")

        tool_fn = TOOLS.get(name)
        invented = _invented_args(name, args, state)
        if tool_fn is None:
            output_str = json.dumps(
                {
                    "status": "error",
                    "message": f"Unknown tool '{name}'. Available tools: {', '.join(TOOLS.keys())}",
                }
            )
        elif invented:
            output_str = json.dumps(
                {
                    "status": "error",
                    "message": f"Values for {', '.join(invented)} were not given by the user. "
                    "Ask the user for them. Do not guess.",
                }
            )
        else:
            try:
                raw_out = tool_fn.invoke(args)
                output_str = raw_out if isinstance(raw_out, str) else json.dumps(raw_out, ensure_ascii=False)
            except ValidationError as exc:
                fields = ", ".join(str(e["loc"][0]) for e in exc.errors())
                output_str = json.dumps(
                    {"status": "error", "message": f"Missing or invalid arguments for '{name}': {fields}"}
                )
            except Exception as exc:
                output_str = json.dumps(
                    {"status": "error", "message": f"Invalid input or tool error in '{name}': {exc}"}
                )

        parsed = _parse_json_safe(output_str)
        new_results.append({"tool": name, "input": args, "output": parsed})
        new_log.append(
            {
                "iteration": iteration,
                "action": name,
                "tool_input": args,
                "tool_output": parsed,
            }
        )
        tool_messages.append(ToolMessage(content=output_str, tool_call_id=call_id, name=name))

    return {
        "messages": tool_messages,
        "tool_results": new_results,
        "log": new_log,
    }


def _finalize_node(state: AgentState) -> dict:
    """Called when MAX_ITERATIONS is reached: summarize what was found and what is unresolved."""
    wrap_up_prompt = HumanMessage(
        content=(
            f"You have reached the maximum limit of {MAX_ITERATIONS} iterations. "
            "Do not call any more tools. Give a final answer based ONLY on the tool "
            "results already collected: clearly state (1) what you found, and "
            "(2) what is still unresolved."
        )
    )
    try:
        response = _get_llm().invoke(state["messages"] + [wrap_up_prompt])
        answer_msg = response if isinstance(response, AIMessage) else AIMessage(content=str(response))
    except Exception as exc:
        answer_msg = AIMessage(
            content=(
                f"Reached the {MAX_ITERATIONS}-iteration limit and could not generate "
                f"a summary due to an LLM error: {exc}"
            )
        )

    new_log = list(state["log"]) + [
        {
            "iteration": state["iterations"],
            "action": "limit_reached_summary",
            "tool_input": None,
            "tool_output": None,
        }
    ]
    return {"messages": [answer_msg], "log": new_log}


def _route_after_llm(state: AgentState) -> str:
    last_msg = state["messages"][-1]
    if getattr(last_msg, "tool_calls", None):
        return "tool_node"
    return END


def _route_after_tools(state: AgentState) -> str:
    if state["iterations"] >= MAX_ITERATIONS:
        return "finalize_node"
    return "llm_node"


def build_agent():
    """Compile and return the LangGraph StateGraph."""
    workflow = StateGraph(AgentState)
    workflow.add_node("llm_node", _llm_node)
    workflow.add_node("tool_node", _tool_node)
    workflow.add_node("finalize_node", _finalize_node)

    workflow.add_edge(START, "llm_node")
    workflow.add_conditional_edges(
        "llm_node",
        _route_after_llm,
        {"tool_node": "tool_node", END: END},
    )
    workflow.add_conditional_edges(
        "tool_node",
        _route_after_tools,
        {"llm_node": "llm_node", "finalize_node": "finalize_node"},
    )
    workflow.add_edge("finalize_node", END)
    return workflow.compile()


_compiled_agent = None


def _get_agent():
    global _compiled_agent
    if _compiled_agent is None:
        _compiled_agent = build_agent()
    return _compiled_agent


def run_agent(question: str) -> dict:
    """Run the Air Quality Advisor LangGraph agent for a single user question."""
    if not isinstance(question, str) or not question.strip():
        return {
            "answer": "Please enter a non-empty question about air quality or your planned activity.",
            "iterations": 0,
            "log": [],
        }

    initial_state: AgentState = {
        "messages": [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=question.strip()),
        ],
        "tool_results": [],
        "iterations": 0,
        "log": [],
    }

    try:
        final_state = _get_agent().invoke(initial_state)
        answer = ""
        for msg in reversed(final_state["messages"]):
            if isinstance(msg, AIMessage) and msg.content:
                answer = msg.content if isinstance(msg.content, str) else str(msg.content)
                break
        return {
            "answer": answer or "I could not generate a response from the available tool results.",
            "iterations": final_state["iterations"],
            "log": final_state["log"],
        }
    except Exception as exc:
        return {
            "answer": f"An unexpected error occurred while running the agent: {exc}",
            "iterations": 0,
            "log": [
                {
                    "iteration": 0,
                    "action": "agent_error",
                    "tool_input": None,
                    "tool_output": {"status": "error", "message": str(exc)},
                }
            ],
        }