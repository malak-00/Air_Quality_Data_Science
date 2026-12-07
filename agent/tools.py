"""LangChain / LangGraph tool wrappers for the Air Quality Advisor.

Wraps the three independent Phase 1 tools:
  1. predict_pm25  -> ML regression model (ml_tool/predict.py)
  2. search_docs   -> ChromaDB semantic search (vector_tool/search_docs.py)
  3. query_graph   -> Neo4j knowledge graph (graph_tool/query_graph.py)

Every tool returns a structured JSON string with a "status" key:
    {"status": "ok", ...}  or  {"status": "error", "message": "..."}
Tools never raise uncaught exceptions so the agent loop cannot crash.
"""

import json
from typing import Literal, Optional

from langchain_core.tools import tool

from graph_tool.query_graph import query_graph as _query_graph
from ml_tool.predict import predict_pm25 as _predict_pm25
from vector_tool.search_docs import search_docs as _search_docs


def _to_json(payload: dict) -> str:
    return json.dumps(payload, ensure_ascii=False)


@tool("predict_pm25")
def predict_pm25_tool(
    temp: float,
    pressure: float,
    dew_point: float,
    rain: float,
    wind_speed: float,
    wind_direction: str = "NE",
    hour: int = 12,
    month: int = 1,
    station: str = "Dongsi",
) -> str:

    try:
        result = _predict_pm25(
            temp=temp,
            pressure=pressure,
            dew_point=dew_point,
            rain=rain,
            wind_speed=wind_speed,
            wind_direction=wind_direction,
            hour=hour,
            month=month,
            station=station,
        )
    except Exception as exc:
        result = {"status": "error", "message": f"ML prediction failed: {exc}"}
    return _to_json(result)


@tool("search_docs")
def search_docs_tool(query: str, k: int = 3) -> str:
    try:
        result = _search_docs(query=query, k=k)
    except Exception as exc:
        result = {"status": "error", "message": f"Document search failed: {exc}"}
    return _to_json(result)


@tool("query_graph")
def query_graph_tool(
    query_type: Literal[
        "category_for_pm25",
        "check_activity",
        "activities_for_category",
        "condition_advice",
        "list_options",
    ],
    pm25: Optional[float] = None,
    activity: Optional[str] = None,
    category: Optional[str] = None,
    condition: Optional[str] = None,
) -> str:

    try:
        result = _query_graph(
            query_type=query_type,
            pm25=pm25,
            activity=activity,
            category=category,
            condition=condition,
        )
    except Exception as exc:
        result = {"status": "error", "message": f"Graph query failed: {exc}"}
    return _to_json(result)


AGENT_TOOLS = [predict_pm25_tool, search_docs_tool, query_graph_tool]

TOOLS = {
    "predict_pm25": predict_pm25_tool,
    "search_docs": search_docs_tool,
    "query_graph": query_graph_tool,
}
