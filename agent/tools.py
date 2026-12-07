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
    """Predict PM2.5 air pollution concentration (in ug/m3) using the ML regression model.

    Use this tool when the user provides weather/environmental conditions or wants
    to compare predicted air pollution across different times or weather scenarios.

    Args:
        temp: Air temperature in Celsius (-30 to 50).
        pressure: Atmospheric pressure in hPa (900 to 1100).
        dew_point: Dew point temperature in Celsius (-40 to 40).
        rain: Rainfall in mm (0 to 100).
        wind_speed: Wind speed in m/s (0 to 50).
        wind_direction: Compass direction such as N, NE, E, SE, S, SW, W, NW (default "NE").
        hour: Hour of day from 0 to 23 (default 12).
        month: Month of year from 1 to 12 (default 1).
        station: Monitoring station name (default "Dongsi").
    """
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
    """Search the ChromaDB air quality document knowledge base for health guidance and facts.

    Use this tool when the user asks about health effects of PM2.5, air pollution
    sources, AQI guidance, weather impacts on air quality, or exposure prevention tips.

    Args:
        query: Natural-language search question or topic.
        k: Number of top matching document passages to return (default 3).
    """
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
    """Query the Neo4j knowledge graph for EPA PM2.5 categories, activity safety, and recommendations.

    Use this tool to map a predicted PM2.5 value to an EPA pollution category,
    check whether an activity is safe or risky, find safe alternatives, or get
    advice for a weather condition.

    Args:
        query_type: One of:
            - "category_for_pm25": requires `pm25`. Returns EPA category and recommendations.
            - "check_activity": requires `activity` and (`pm25` or `category`). Returns safety
              status (SAFE_WHEN, CAUTION_WHEN, NOT_RECOMMENDED_WHEN), recommendations, and
              safe alternative activities.
            - "activities_for_category": requires `pm25` or `category`. Groups all activities
              by safe, caution, and not_recommended.
            - "condition_advice": requires `condition`. Returns weather effect and advice.
            - "list_options": lists all valid activities, categories, and conditions.
        pm25: Numeric PM2.5 concentration in ug/m3 (non-negative).
        activity: Activity name (e.g., walking, jogging, cycling, outdoor_picnic,
            outdoor_sports, indoor_exercise).
        category: EPA category name (e.g., Good, Moderate, Unhealthy for Sensitive Groups,
            Unhealthy, Very Unhealthy, Hazardous).
        condition: Weather condition (e.g., calm_wind, high_wind, rain, high_humidity,
            extreme_heat).
    """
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
