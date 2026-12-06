"""Neo4j knowledge-graph tool for the Air Quality Advisor.

Runs fixed, parameterized Cypher queries against the graph populated by
graph_tool/setup_graph.py.

Return shape (consistent with agent/tools.py):
    {"status": "ok", "query_type": "...", "results": [ {...}, ... ]}
    {"status": "error", "message": "..."}
"""

import atexit
import json
import os
from typing import Optional

from dotenv import load_dotenv
from neo4j import GraphDatabase
from neo4j.exceptions import Neo4jError, ServiceUnavailable

_driver = None
_database = "neo4j"

VALID_QUERY_TYPES = (
    "category_for_pm25",
    "check_activity",
    "activities_for_category",
    "condition_advice",
    "list_options",
)


def _get_driver():
    """Lazily initialize and reuse the Neo4j driver using .env credentials."""
    global _driver, _database
    if _driver is None:
        load_dotenv()
        uri = os.getenv("NEO4J_URI")
        user = os.getenv("NEO4J_USER") or os.getenv("NEO4J_USERNAME")
        password = os.getenv("NEO4J_PASSWORD")
        _database = os.getenv("NEO4J_DATABASE", "neo4j")

        missing = [
            name
            for name, val in [
                ("NEO4J_URI", uri),
                ("NEO4J_USER", user),
                ("NEO4J_PASSWORD", password),
            ]
            if not val
        ]
        if missing:
            raise RuntimeError(
                f"Missing Neo4j environment variables: {', '.join(missing)}"
            )

        _driver = GraphDatabase.driver(uri, auth=(user, password))
        atexit.register(_close_driver)
    return _driver, _database


def _close_driver():
    global _driver
    if _driver is not None:
        _driver.close()
        _driver = None


def _normalize_key(value: str) -> str:
    """Normalize names like 'Outdoor Picnic' -> 'outdoor_picnic'."""
    return value.strip().lower().replace("-", "_").replace(" ", "_")


def _validate_pm25(pm25) -> tuple[Optional[float], Optional[str]]:
    try:
        num = float(pm25)
    except (TypeError, ValueError):
        return None, f"'pm25' must be a number, got {pm25!r}"
    if num < 0:
        return None, f"'pm25' cannot be negative, got {num}"
    return num, None


def _resolve_category_name(session, pm25=None, category: Optional[str] = None) -> tuple[Optional[str], Optional[str]]:
    """Resolve a PollutionCategory name from either pm25 or category text."""
    if pm25 is not None:
        val, err = _validate_pm25(pm25)
        if err:
            return None, err
        rec = session.run(
            """
            MATCH (c:PollutionCategory)
            WHERE c.min_pm25 <= $pm25 AND $pm25 < c.max_pm25
            RETURN c.name AS name
            """,
            pm25=val,
        ).single()
        if not rec:
            return None, f"No pollution category matched pm25={val}"
        return rec["name"], None

    if category:
        rec = session.run(
            """
            MATCH (c:PollutionCategory)
            WHERE toLower(c.name) = toLower($category)
            RETURN c.name AS name
            """,
            category=category.strip(),
        ).single()
        if not rec:
            return None, f"Unknown pollution category {category!r}. Use query_type='list_options' to see valid categories."
        return rec["name"], None

    return None, "Provide either 'pm25' or 'category'."


def query_graph(
    query_type: str,
    pm25: Optional[float] = None,
    activity: Optional[str] = None,
    category: Optional[str] = None,
    condition: Optional[str] = None,
) -> dict:
    """Query the Air Quality Neo4j knowledge graph using a named lookup.

    Supported query_type values:
    - "category_for_pm25": Requires `pm25`. Returns the matching EPA category and recommendations.
    - "check_activity": Requires `activity` and (`pm25` or `category`). Returns safety status,
      recommendations, and safe alternative activities.
    - "activities_for_category": Requires `pm25` or `category`. Returns all activities grouped
      by safe, caution, and not_recommended.
    - "condition_advice": Requires `condition` (e.g. 'calm_wind', 'rain'). Returns weather effect
      and recommendations.
    - "list_options": Lists all valid activities, pollution categories, and weather conditions.
    """
    if not isinstance(query_type, str) or query_type.strip() not in VALID_QUERY_TYPES:
        return {
            "status": "error",
            "message": f"Invalid query_type {query_type!r}. Valid options: {', '.join(VALID_QUERY_TYPES)}",
        }

    qtype = query_type.strip()

    try:
        driver, database = _get_driver()
        with driver.session(database=database) as session:
            # 1. category_for_pm25
            if qtype == "category_for_pm25":
                if pm25 is None:
                    return {"status": "error", "message": "'pm25' is required for 'category_for_pm25'."}
                val, err = _validate_pm25(pm25)
                if err:
                    return {"status": "error", "message": err}

                record = session.run(
                    """
                    MATCH (c:PollutionCategory)
                    WHERE c.min_pm25 <= $pm25 AND $pm25 < c.max_pm25
                    OPTIONAL MATCH (c)-[:HAS_RECOMMENDATION]->(r:Recommendation)
                    RETURN c.name AS category,
                           c.severity AS severity,
                           c.min_pm25 AS min_pm25,
                           c.max_pm25 AS max_pm25,
                           c.health_impact AS health_impact,
                           collect({text: r.text, audience: r.audience}) AS recommendations
                    """,
                    pm25=val,
                ).single()

                if not record:
                    return {"status": "error", "message": f"No category found for pm25={val}"}

                return {
                    "status": "ok",
                    "query_type": qtype,
                    "results": [{"pm25": val, **dict(record)}],
                }

            # 2. check_activity
            if qtype == "check_activity":
                if not activity or not isinstance(activity, str):
                    return {"status": "error", "message": "'activity' is required for 'check_activity'."}

                cat_name, err = _resolve_category_name(session, pm25=pm25, category=category)
                if err:
                    return {"status": "error", "message": err}

                act_key = _normalize_key(activity)
                record = session.run(
                    """
                    MATCH (a:Activity {name: $activity})-[rel]->(c:PollutionCategory {name: $category})
                    OPTIONAL MATCH (c)-[:HAS_RECOMMENDATION]->(r:Recommendation)
                    WITH a, rel, c, collect(DISTINCT {text: r.text, audience: r.audience}) AS recommendations
                    OPTIONAL MATCH (alt:Activity)-[:SAFE_WHEN]->(c)
                    WHERE alt.name <> a.name
                    RETURN a.name AS activity,
                           a.display_name AS activity_display_name,
                           a.intensity AS intensity,
                           a.environment AS environment,
                           c.name AS category,
                           c.severity AS severity,
                           c.health_impact AS health_impact,
                           type(rel) AS suitability,
                           recommendations,
                           collect(DISTINCT alt.display_name) AS safe_alternatives
                    """,
                    activity=act_key,
                    category=cat_name,
                ).single()

                if not record:
                    return {
                        "status": "error",
                        "message": f"Activity {activity!r} not found. Use query_type='list_options' to see valid activities.",
                    }

                row = dict(record)
                if pm25 is not None:
                    row["pm25"] = float(pm25)
                return {"status": "ok", "query_type": qtype, "results": [row]}

            # 3. activities_for_category
            if qtype == "activities_for_category":
                cat_name, err = _resolve_category_name(session, pm25=pm25, category=category)
                if err:
                    return {"status": "error", "message": err}

                rows = session.run(
                    """
                    MATCH (a:Activity)-[rel]->(c:PollutionCategory {name: $category})
                    RETURN a.name AS activity,
                           a.display_name AS display_name,
                           a.environment AS environment,
                           a.intensity AS intensity,
                           type(rel) AS suitability
                    ORDER BY a.display_name
                    """,
                    category=cat_name,
                )

                grouped = {"safe": [], "caution": [], "not_recommended": []}
                status_map = {
                    "SAFE_WHEN": "safe",
                    "CAUTION_WHEN": "caution",
                    "NOT_RECOMMENDED_WHEN": "not_recommended",
                }
                for r in rows:
                    bucket = status_map.get(r["suitability"])
                    if bucket:
                        grouped[bucket].append(
                            {
                                "activity": r["activity"],
                                "display_name": r["display_name"],
                                "environment": r["environment"],
                                "intensity": r["intensity"],
                            }
                        )

                result_row = {"category": cat_name, **grouped}
                if pm25 is not None:
                    result_row["pm25"] = float(pm25)
                return {"status": "ok", "query_type": qtype, "results": [result_row]}

            # 4. condition_advice
            if qtype == "condition_advice":
                if not condition or not isinstance(condition, str):
                    return {"status": "error", "message": "'condition' is required for 'condition_advice'."}

                cond_key = _normalize_key(condition)
                record = session.run(
                    """
                    MATCH (e:EnvironmentalCondition {name: $condition})
                    OPTIONAL MATCH (e)-[:HAS_RECOMMENDATION]->(r:Recommendation)
                    RETURN e.name AS condition,
                           e.display_name AS display_name,
                           e.effect AS effect,
                           collect({text: r.text, audience: r.audience}) AS recommendations
                    """,
                    condition=cond_key,
                ).single()

                if not record:
                    return {
                        "status": "error",
                        "message": f"Unknown condition {condition!r}. Use query_type='list_options' to see valid conditions.",
                    }

                return {"status": "ok", "query_type": qtype, "results": [dict(record)]}

            # 5. list_options
            if qtype == "list_options":
                activities = [
                    r["name"]
                    for r in session.run("MATCH (a:Activity) RETURN a.name AS name ORDER BY a.name")
                ]
                categories = [
                    r["name"]
                    for r in session.run(
                        "MATCH (c:PollutionCategory) RETURN c.name AS name ORDER BY c.severity"
                    )
                ]
                conditions = [
                    r["name"]
                    for r in session.run(
                        "MATCH (e:EnvironmentalCondition) RETURN e.name AS name ORDER BY e.name"
                    )
                ]
                return {
                    "status": "ok",
                    "query_type": qtype,
                    "results": [
                        {
                            "activities": activities,
                            "categories": categories,
                            "conditions": conditions,
                        }
                    ],
                }

    except (ServiceUnavailable, Neo4jError, RuntimeError, OSError) as exc:
        return {"status": "error", "message": f"Neo4j query failed: {exc}"}


if __name__ == "__main__":
    tests = [
        ("list_options", {}),
        ("category_for_pm25", {"pm25": 48.9}),
        ("check_activity", {"activity": "jogging", "pm25": 48.9}),
        ("check_activity", {"activity": "walking", "pm25": 18.0}),
        ("activities_for_category", {"pm25": 95.0}),
        ("condition_advice", {"condition": "calm_wind"}),
        # Error-handling tests
        ("check_activity", {"activity": "skydiving", "pm25": 20.0}),
        ("category_for_pm25", {"pm25": -5}),
        ("unknown_lookup", {}),
    ]
    for qtype, kwargs in tests:
        print(f"=== {qtype} {kwargs} ===")
        print(json.dumps(query_graph(qtype, **kwargs), indent=2))
