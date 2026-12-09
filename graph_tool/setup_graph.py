"""Populate the Neo4j knowledge graph for the Air Quality Advisor.

Run once (safe to re-run; uses MERGE so it will not create duplicates):
    python -m graph_tool.setup_graph
"""

import os
from dotenv import load_dotenv
from neo4j import GraphDatabase


# ---------------------------------------------------------------------------
# 1. Knowledge Graph Data
# ---------------------------------------------------------------------------


# US EPA PM2.5 breakpoints (ug/m3)
# Contiguous half-open intervals [min_pm25, max_pm25) ensure every value >= 0
# maps to exactly one category
POLLUTION_CATEGORIES = [
    {
        "name": "Good",
        "min_pm25": 0.0,
        "max_pm25": 9.0,
        "severity": 1,
        "health_impact": "Air quality is satisfactory, and air pollution poses little or no risk.",
    },
    {
        "name": "Moderate",
        "min_pm25": 9.0,
        "max_pm25": 35.4,
        "severity": 2,
        "health_impact": "Air quality is acceptable, though unusually sensitive people may experience mild symptoms.",
    },
    {
        "name": "Unhealthy for Sensitive Groups",
        "min_pm25": 35.4,
        "max_pm25": 55.4,
        "severity": 3,
        "health_impact": "Members of sensitive groups (children, older adults, people with asthma or heart disease) may experience health effects.",
    },
    {
        "name": "Unhealthy",
        "min_pm25": 55.4,
        "max_pm25": 150.4,
        "severity": 4,
        "health_impact": "Everyone may begin to experience health effects; sensitive groups may experience more serious effects.",
    },
    {
        "name": "Very Unhealthy",
        "min_pm25": 150.4,
        "max_pm25": 250.4,
        "severity": 5,
        "health_impact": "Health alert: the risk of health effects is increased for everyone.",
    },
    {
        "name": "Hazardous",
        "min_pm25": 250.4,
        "max_pm25": 99999.0,
        "severity": 6,
        "health_impact": "Health warning of emergency conditions: everyone is more likely to be affected.",
    },
]

ACTIVITIES = [
    {"name": "walking", "display_name": "Walking", "intensity": "low", "environment": "outdoor"},
    {"name": "outdoor_picnic", "display_name": "Outdoor Picnic", "intensity": "low", "environment": "outdoor"},
    {"name": "jogging", "display_name": "Jogging", "intensity": "high", "environment": "outdoor"},
    {"name": "cycling", "display_name": "Cycling", "intensity": "high", "environment": "outdoor"},
    {"name": "outdoor_sports", "display_name": "Outdoor Sports", "intensity": "high", "environment": "outdoor"},
    {"name": "indoor_exercise", "display_name": "Indoor Exercise", "intensity": "moderate", "environment": "indoor"},
]

ENVIRONMENTAL_CONDITIONS = [
    {
        "name": "calm_wind",
        "display_name": "Calm Wind",
        "effect": "Low wind speed traps fine particulate matter near the ground, keeping PM2.5 elevated.",
    },
    {
        "name": "high_wind",
        "display_name": "High Wind",
        "effect": "Stronger winds help disperse PM2.5 particles and generally improve local air quality.",
    },
    {
        "name": "rain",
        "display_name": "Rain",
        "effect": "Precipitation washes suspended particulate matter out of the air, often lowering PM2.5.",
    },
    {
        "name": "high_humidity",
        "display_name": "High Humidity",
        "effect": "High humidity can keep fine particles suspended longer and make breathing feel heavier.",
    },
    {
        "name": "extreme_heat",
        "display_name": "Extreme Heat",
        "effect": "High temperatures add cardiovascular strain and compound the health risks of air pollution.",
    },
]

RECOMMENDATIONS = [
    {
        "id": "proceed_normally",
        "text": "Proceed with normal outdoor activities.",
        "audience": "general",
    },
    {
        "id": "sensitive_limit_prolonged",
        "text": "Unusually sensitive people should consider reducing prolonged or heavy outdoor exertion.",
        "audience": "sensitive_groups",
    },
    {
        "id": "take_breaks",
        "text": "Shorten outdoor sessions and take more frequent breaks.",
        "audience": "general",
    },
    {
        "id": "move_indoors",
        "text": "Move vigorous exercise and prolonged activities indoors.",
        "audience": "general",
    },
    {
        "id": "wear_n95",
        "text": "Wear a well-fitting N95 or KN95 mask if you must spend time outdoors.",
        "audience": "general",
    },
    {
        "id": "close_windows_purifier",
        "text": "Keep windows closed and run an indoor air purifier if available.",
        "audience": "general",
    },
    {
        "id": "avoid_all_outdoor",
        "text": "Avoid all outdoor physical activity and remain indoors.",
        "audience": "general",
    },
    {
        "id": "reschedule_better_wind",
        "text": "Consider rescheduling outdoor plans for a time with stronger wind or after rain.",
        "audience": "general",
    },
    {
        "id": "stay_hydrated_shade",
        "text": "Stay hydrated, seek shade, and avoid peak midday heat when exercising.",
        "audience": "general",
    },
    {
        "id": "check_before_going",
        "text": "Check updated PM2.5 levels before heading out, as weather shifts can quickly change air quality.",
        "audience": "general",
    },
]

# Maps (activity_name, category_name) -> relationship type
ACTIVITY_RULES = {
    "walking": {
        "Good": "SAFE_WHEN",
        "Moderate": "SAFE_WHEN",
        "Unhealthy for Sensitive Groups": "CAUTION_WHEN",
        "Unhealthy": "NOT_RECOMMENDED_WHEN",
        "Very Unhealthy": "NOT_RECOMMENDED_WHEN",
        "Hazardous": "NOT_RECOMMENDED_WHEN",
    },
    "outdoor_picnic": {
        "Good": "SAFE_WHEN",
        "Moderate": "SAFE_WHEN",
        "Unhealthy for Sensitive Groups": "CAUTION_WHEN",
        "Unhealthy": "NOT_RECOMMENDED_WHEN",
        "Very Unhealthy": "NOT_RECOMMENDED_WHEN",
        "Hazardous": "NOT_RECOMMENDED_WHEN",
    },
    "jogging": {
        "Good": "SAFE_WHEN",
        "Moderate": "CAUTION_WHEN",
        "Unhealthy for Sensitive Groups": "NOT_RECOMMENDED_WHEN",
        "Unhealthy": "NOT_RECOMMENDED_WHEN",
        "Very Unhealthy": "NOT_RECOMMENDED_WHEN",
        "Hazardous": "NOT_RECOMMENDED_WHEN",
    },
    "cycling": {
        "Good": "SAFE_WHEN",
        "Moderate": "CAUTION_WHEN",
        "Unhealthy for Sensitive Groups": "NOT_RECOMMENDED_WHEN",
        "Unhealthy": "NOT_RECOMMENDED_WHEN",
        "Very Unhealthy": "NOT_RECOMMENDED_WHEN",
        "Hazardous": "NOT_RECOMMENDED_WHEN",
    },
    "outdoor_sports": {
        "Good": "SAFE_WHEN",
        "Moderate": "CAUTION_WHEN",
        "Unhealthy for Sensitive Groups": "NOT_RECOMMENDED_WHEN",
        "Unhealthy": "NOT_RECOMMENDED_WHEN",
        "Very Unhealthy": "NOT_RECOMMENDED_WHEN",
        "Hazardous": "NOT_RECOMMENDED_WHEN",
    },
    "indoor_exercise": {
        "Good": "SAFE_WHEN",
        "Moderate": "SAFE_WHEN",
        "Unhealthy for Sensitive Groups": "SAFE_WHEN",
        "Unhealthy": "SAFE_WHEN",
        "Very Unhealthy": "SAFE_WHEN",
        "Hazardous": "SAFE_WHEN",
    },
}

CATEGORY_RECOMMENDATIONS = {
    "Good": ["proceed_normally"],
    "Moderate": ["proceed_normally", "sensitive_limit_prolonged"],
    "Unhealthy for Sensitive Groups": ["sensitive_limit_prolonged", "take_breaks", "move_indoors"],
    "Unhealthy": ["move_indoors", "wear_n95", "close_windows_purifier"],
    "Very Unhealthy": ["avoid_all_outdoor", "wear_n95", "close_windows_purifier"],
    "Hazardous": ["avoid_all_outdoor", "close_windows_purifier"],
}

CONDITION_RECOMMENDATIONS = {
    "calm_wind": ["reschedule_better_wind", "check_before_going"],
    "high_wind": ["check_before_going"],
    "rain": ["check_before_going"],
    "high_humidity": ["take_breaks", "stay_hydrated_shade"],
    "extreme_heat": ["stay_hydrated_shade", "move_indoors"],
}


# ---------------------------------------------------------------------------
# 2. Setup Routine
# ---------------------------------------------------------------------------

def get_connection_config() -> tuple[str, str, str, str]:
    load_dotenv()
    uri = os.getenv("NEO4J_URI")
    user = os.getenv("NEO4J_USER") or os.getenv("NEO4J_USERNAME")
    password = os.getenv("NEO4J_PASSWORD")
    database = os.getenv("NEO4J_DATABASE", "neo4j")

    missing = [name for name, val in [
        ("NEO4J_URI", uri),
        ("NEO4J_USER", user),
        ("NEO4J_PASSWORD", password),
    ] if not val]
    if missing:
        raise RuntimeError(f"Missing required environment variables in .env: {', '.join(missing)}")

    return uri, user, password, database


def setup_graph() -> None:
    uri, user, password, database = get_connection_config()

    with GraphDatabase.driver(uri, auth=(user, password)) as driver:
        driver.verify_connectivity()
        with driver.session(database=database) as session:
            # Uniqueness constraints so MERGE stays fast and duplicate-free
            constraints = [
                "CREATE CONSTRAINT category_name IF NOT EXISTS FOR (c:PollutionCategory) REQUIRE c.name IS UNIQUE",
                "CREATE CONSTRAINT activity_name IF NOT EXISTS FOR (a:Activity) REQUIRE a.name IS UNIQUE",
                "CREATE CONSTRAINT condition_name IF NOT EXISTS FOR (e:EnvironmentalCondition) REQUIRE e.name IS UNIQUE",
                "CREATE CONSTRAINT recommendation_id IF NOT EXISTS FOR (r:Recommendation) REQUIRE r.id IS UNIQUE",
            ]
            for stmt in constraints:
                session.run(stmt)

            # Create / update nodes
            session.run(
                """
                UNWIND $rows AS row
                MERGE (c:PollutionCategory {name: row.name})
                SET c.min_pm25 = row.min_pm25,
                    c.max_pm25 = row.max_pm25,
                    c.severity = row.severity,
                    c.health_impact = row.health_impact
                """,
                rows=POLLUTION_CATEGORIES,
            )

            session.run(
                """
                UNWIND $rows AS row
                MERGE (a:Activity {name: row.name})
                SET a.display_name = row.display_name,
                    a.intensity = row.intensity,
                    a.environment = row.environment
                """,
                rows=ACTIVITIES,
            )

            session.run(
                """
                UNWIND $rows AS row
                MERGE (e:EnvironmentalCondition {name: row.name})
                SET e.display_name = row.display_name,
                    e.effect = row.effect
                """,
                rows=ENVIRONMENTAL_CONDITIONS,
            )

            session.run(
                """
                UNWIND $rows AS row
                MERGE (r:Recommendation {id: row.id})
                SET r.text = row.text,
                    r.audience = row.audience
                """,
                rows=RECOMMENDATIONS,
            )

            # Create Activity -> PollutionCategory relationships
            # Group by relationship type so Cypher uses fixed, safe relationship names
            for rel_type in ("SAFE_WHEN", "CAUTION_WHEN", "NOT_RECOMMENDED_WHEN"):
                pairs = [
                    {"activity": act, "category": cat}
                    for act, rules in ACTIVITY_RULES.items()
                    for cat, rtype in rules.items()
                    if rtype == rel_type
                ]
                session.run(
                    f"""
                    UNWIND $pairs AS p
                    MATCH (a:Activity {{name: p.activity}})
                    MATCH (c:PollutionCategory {{name: p.category}})
                    MERGE (a)-[:{rel_type}]->(c)
                    """,
                    pairs=pairs,
                )

            # Create PollutionCategory -> Recommendation relationships
            cat_rec_pairs = [
                {"category": cat, "rec_id": rec_id}
                for cat, rec_ids in CATEGORY_RECOMMENDATIONS.items()
                for rec_id in rec_ids
            ]
            session.run(
                """
                UNWIND $pairs AS p
                MATCH (c:PollutionCategory {name: p.category})
                MATCH (r:Recommendation {id: p.rec_id})
                MERGE (c)-[:HAS_RECOMMENDATION]->(r)
                """,
                pairs=cat_rec_pairs,
            )

            # Create EnvironmentalCondition -> Recommendation relationships
            cond_rec_pairs = [
                {"condition": cond, "rec_id": rec_id}
                for cond, rec_ids in CONDITION_RECOMMENDATIONS.items()
                for rec_id in rec_ids
            ]
            session.run(
                """
                UNWIND $pairs AS p
                MATCH (e:EnvironmentalCondition {name: p.condition})
                MATCH (r:Recommendation {id: p.rec_id})
                MERGE (e)-[:HAS_RECOMMENDATION]->(r)
                """,
                pairs=cond_rec_pairs,
            )

            # Print verification summary
            node_count = session.run("MATCH (n) RETURN count(n) AS count").single()["count"]
            rel_count = session.run("MATCH ()-[r]->() RETURN count(r) AS count").single()["count"]
            print(f"Neo4j graph setup complete: {node_count} nodes, {rel_count} relationships.")


if __name__ == "__main__":
    setup_graph()
