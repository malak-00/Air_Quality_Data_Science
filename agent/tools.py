"""Registry of the three tools the agent can call. OWNERS: agent team.

Every tool returns a dict with a "status" key:
    {"status": "ok", ...}  or  {"status": "error", "message": "..."}
Convert these into LangGraph/LangChain tools here (names + descriptions
tell the LLM when to use each one).
"""
from ml_tool.predict import predict_pm25
from vector_tool.search_docs import search_docs
from graph_tool.query_graph import query_graph

TOOLS = {
    "predict_pm25": predict_pm25,   # ML regression
    "search_docs": search_docs,     # ChromaDB semantic search
    "query_graph": query_graph,     # Neo4j graph query
}
