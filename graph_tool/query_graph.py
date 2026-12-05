"""Neo4j tool. OWNER: graph-DB teammate.

TODO: put the Cypher setup script in graph_tool/setup_graph.cypher (or .py),
then implement query_graph below. Read credentials from the .env file,
never hard-code them.

Suggested graph: Activity -[NOT_RECOMMENDED_WHEN]-> PollutionCategory,
PollutionCategory -[HAS_RECOMMENDATION]-> Recommendation, and so on.

Keep this return shape so the agent can rely on it:
    {"status": "ok", "results": [ {...row...}, ... ]}
    {"status": "error", "message": "..."}
"""


def query_graph(query: str) -> dict:
    """STUB. Run a graph lookup (e.g. category for a PM2.5 value, or
    which activities are advised against in a category)."""
    return {"status": "error", "message": "Neo4j tool not implemented yet"}
