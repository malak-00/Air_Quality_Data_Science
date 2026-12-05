"""ChromaDB tool. OWNER: vector-DB teammate.

TODO: collect docs into vector_tool/docs/, chunk them, embed and store in
ChromaDB (put the build code in a separate script, e.g. build_index.py),
then implement search_docs below.

Keep this return shape so the agent can rely on it:
    {"status": "ok", "results": [{"text": "...", "source": "who_guidelines.pdf"}]}
    {"status": "error", "message": "..."}
"""


def search_docs(query: str, k: int = 3) -> dict:
    """STUB. Return the k most relevant passages for the query."""
    return {"status": "error", "message": "ChromaDB tool not implemented yet"}
