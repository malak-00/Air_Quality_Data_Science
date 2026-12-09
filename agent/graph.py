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
import math
import os
import re
from typing import Annotated, Optional, TypedDict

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
- Base your final answer ONLY on tool outputs. Never invent PM2.5 numbers, pollution categories, recommendations, document names, URLs, or feature-level explanations that the ML model did not provide.
- When citing a document from search_docs, use only the plain filename from its `source` field. Never fabricate a URL or markdown link (such as example.com) unless a verified URL appeared in a tool output.
- Never guess weather values. Only call predict_pm25 with numbers the user actually wrote in their message, and pass every weather and time value the user provided (including hour, month, wind_direction, and station). If required weather values (temp, pressure, dew_point, rain, wind_speed) are missing, ask the user for them instead of guessing.
- Mandatory step after every successful predict_pm25 result: you MUST call query_graph before giving your final answer. Use query_type "check_activity" with BOTH the activity and the predicted pm25 when the user specifically asks about an activity; otherwise, use query_type "category_for_pm25" with the predicted pm25. Never name a pollution category, or say an activity is safe or unsafe, without a query_graph result.
- Only call tools needed for the user's question, and stop immediately to give your final answer once the requested task is completed. Never make additional query_graph calls merely because other query types are available:
  * Only call "condition_advice" if the user asks about a specific weather condition and gives enough information to identify a valid condition (calm_wind, high_wind, rain, high_humidity, extreme_heat). Never pass a pollution category as a condition.
  * Only call "activities_for_category" if the user asks for activity recommendations or activity classifications.
  * Only call "list_options" if the user asks about available options.
- When comparing two time periods or weather scenarios, evaluate each scenario with the tools and recommend the better option clearly.
- If a tool returns {"status": "error", ...}, do not retry with unrelated query types. Retry only when the missing or corrected information is available and the retry is genuinely relevant to the user's question; otherwise, answer using the available tool results and briefly explain what remains unresolved.
- Do not repeat a tool call that already succeeded with the same inputs.
- If you used default values for hour, month, wind_direction or station, say so in your final answer.
- If the user asks about health effects, protection, or reducing exposure, call search_docs with a relevant query. Only give advice that appears in tool results. Do not add tips from your own knowledge, and do not end with offers of more help."""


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


URL_RE = re.compile(r"https?://[^\s)\]>\"']+")
MD_LINK_RE = re.compile(r"\[([^\]]+)\]\((https?://[^)\s]+)\)")


def _verified_urls(state: AgentState) -> set[str]:
    """Collect any http(s) URLs that actually appeared in tool outputs or user messages."""
    chunks = [json.dumps(state.get("tool_results", []), ensure_ascii=False, default=str)]
    chunks.extend(
        m.content for m in state.get("messages", []) if isinstance(m, HumanMessage) and isinstance(m.content, str)
    )
    return set(URL_RE.findall(" ".join(chunks)))


def _strip_unverified_urls(text: str, state: AgentState) -> str:
    """Remove any fabricated URLs not present in verified tool outputs."""
    if not text or ("http://" not in text and "https://" not in text):
        return text
    allowed = _verified_urls(state)

    def _replace_md(match: re.Match) -> str:
        label, url = match.group(1), match.group(2)
        return match.group(0) if url in allowed else label

    cleaned = MD_LINK_RE.sub(_replace_md, text)
    cleaned = URL_RE.sub(lambda m: m.group(0) if m.group(0) in allowed else "", cleaned)
    return re.sub(r" {2,}", " ", cleaned)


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
        if isinstance(response, AIMessage) and isinstance(response.content, str):
            cleaned = _strip_unverified_urls(response.content, state)
            if cleaned != response.content:
                response = AIMessage(content=cleaned)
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


PM25_QUERY_TYPES = {"category_for_pm25", "check_activity", "activities_for_category"}


def _as_finite_float(value) -> Optional[float]:
    """Return float(value) if value is a finite non-boolean number, else None."""
    if isinstance(value, bool) or value is None:
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def _extract_prediction_state(
    results: list[dict],
) -> tuple[bool, Optional[float], Optional[str]]:
    """Extract a single unambiguous PM2.5 prediction (or error reason) from predict_pm25 entries."""
    preds = [r for r in results if r.get("tool") == "predict_pm25"]
    if not preds:
        return False, None, None

    latest_out = preds[-1].get("output")
    latest_val = (
        _as_finite_float(latest_out.get("pm25"))
        if isinstance(latest_out, dict) and latest_out.get("status") == "ok"
        else None
    )
    if latest_val is None:
        reason = (
            latest_out.get("message")
            if isinstance(latest_out, dict) and latest_out.get("message")
            else "predict_pm25 did not return a valid numerical pm25 value"
        )
        return True, None, f"prerequisite 'predict_pm25' failed: {reason}"

    ok_values = set()
    ok_inputs = set()
    for entry in preds:
        out = entry.get("output")
        if isinstance(out, dict) and out.get("status") == "ok":
            val = _as_finite_float(out.get("pm25"))
            if val is not None:
                ok_values.add(val)
                inp = out.get("inputs") if isinstance(out.get("inputs"), dict) else entry.get("input", {})
                ok_inputs.add(json.dumps(inp, sort_keys=True, default=str))

    if len(ok_values) == 1 and len(ok_inputs) == 1:
        return True, latest_val, None

    return (
        True,
        None,
        "multiple different 'predict_pm25' results exist; provide the explicit numeric 'pm25' for the intended scenario",
    )


def _resolve_graph_args(
    args: dict,
    has_prediction: bool,
    predicted_pm25: Optional[float],
    prediction_error: Optional[str],
) -> tuple[dict, Optional[str]]:
    """Resolve a query_graph call's pm25 argument using the batch or prior predict_pm25 output."""
    resolved = dict(args)
    if not has_prediction:
        return resolved, None

    if _as_finite_float(resolved.get("pm25")) is not None:
        return resolved, None

    query_type = resolved.get("query_type")
    has_category = isinstance(resolved.get("category"), str) and bool(resolved["category"].strip())
    has_pm25_placeholder = "pm25" in resolved and resolved.get("pm25") is not None

    if query_type not in PM25_QUERY_TYPES and not has_pm25_placeholder:
        return resolved, None
    if has_category and query_type != "category_for_pm25" and not has_pm25_placeholder:
        return resolved, None

    if predicted_pm25 is None:
        detail = prediction_error or "prerequisite 'predict_pm25' failed."
        return resolved, f"Skipped 'query_graph' because {detail}"

    resolved["pm25"] = predicted_pm25
    return resolved, None


def _tool_node(state: AgentState) -> dict:
    """Execute the tool(s) selected by the LLM and return structured JSON results."""
    last_msg = state["messages"][-1]
    tool_calls = getattr(last_msg, "tool_calls", []) or []

    has_batch_prediction = any(call.get("name") == "predict_pm25" for call in tool_calls)
    indexed_calls = list(enumerate(tool_calls))
    if has_batch_prediction:
        indexed_calls.sort(key=lambda item: 0 if item[1].get("name") == "predict_pm25" else 1)

    tool_messages_by_idx: list[Optional[ToolMessage]] = [None] * len(tool_calls)
    new_results = list(state["tool_results"])
    new_log = list(state["log"])
    iteration = state["iterations"]
    batch_pred_results: list[dict] = []

    for orig_idx, call in indexed_calls:
        name = call.get("name", "")
        args = dict(call.get("args", {}) or {})
        call_id = call.get("id", f"call_{iteration}_{name}")

        skip_error: Optional[str] = None
        if name == "query_graph":
            pred_source = batch_pred_results if has_batch_prediction else state["tool_results"]
            has_pred, pred_pm25, pred_err = _extract_prediction_state(pred_source)
            args, skip_error = _resolve_graph_args(args, has_pred, pred_pm25, pred_err)

        tool_fn = TOOLS.get(name)
        invented = _invented_args(name, args, state)
        if tool_fn is None:
            output_str = json.dumps(
                {
                    "status": "error",
                    "message": f"Unknown tool '{name}'. Available tools: {', '.join(TOOLS.keys())}",
                }
            )
        elif skip_error is not None:
            output_str = json.dumps({"status": "error", "message": skip_error})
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
        result_entry = {"tool": name, "input": args, "output": parsed}
        if name == "predict_pm25":
            batch_pred_results.append(result_entry)

        new_results.append(result_entry)
        new_log.append(
            {
                "iteration": iteration,
                "action": name,
                "tool_input": args,
                "tool_output": parsed,
            }
        )
        tool_messages_by_idx[orig_idx] = ToolMessage(content=output_str, tool_call_id=call_id, name=name)

    return {
        "messages": [msg for msg in tool_messages_by_idx if msg is not None],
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
            "(2) what is still unresolved. Do not invent PM2.5 numbers, pollution "
            "categories, recommendations, document names, URLs/links, or feature-level "
            "explanations that the tools did not provide. Cite document sources only by "
            "their plain filename from the `source` field."
        )
    )
    try:
        response = _get_llm().invoke(state["messages"] + [wrap_up_prompt])
        raw_content = response.content if isinstance(response, AIMessage) else str(response)
        content = raw_content if isinstance(raw_content, str) else str(raw_content)
        answer_msg = AIMessage(content=_strip_unverified_urls(content, state))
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