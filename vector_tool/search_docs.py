"""
Provides semantic search over the ChromaDB air quality knowledge base.

The search_docs() function accepts a natural-language query and returns
the most relevant text passages along with their source filenames.

This function is designed to be used as a tool by the LangGraph agent.

Expected return:
    {"status": "ok", "results": [{"text": "...", "source": "..."}]}
    {"status": "error", "message": "..."}
"""
from pathlib import Path
import chromadb

BASE_DIR = Path(__file__).resolve().parent
DB_DIR = BASE_DIR / "chroma_db"

COLLECTION_NAME = "air_quality_knowledge"


def search_docs(query: str, k: int = 3) -> dict:
    """Search the air quality knowledge base for relevant passages."""

    try:
        if not isinstance(query, str) or not query.strip():
            return {
                "status": "error",
                "message": "Search query cannot be empty."
            }

        if not isinstance(k, int) or isinstance(k, bool) or k <= 0:
            return {
                "status": "error",
                "message": "k must be a positive integer."
            }

        client = chromadb.PersistentClient(path=str(DB_DIR))

        collection = client.get_collection(
            name=COLLECTION_NAME
        )

        total_records = collection.count()

        if total_records == 0:
            return {
                "status": "ok",
                "results": []
            }

        results = collection.query(
            query_texts=[query.strip()],
            n_results=min(k, total_records)
        )

        documents = results["documents"][0]
        metadatas = results["metadatas"][0]

        formatted_results = []

        for text, metadata in zip(documents, metadatas):
            formatted_results.append({
                "text": text,
                "source": metadata.get("source", "unknown")
            })

        return {
            "status": "ok",
            "results": formatted_results
        }

    except Exception as e:
        return {
            "status": "error",
            "message": str(e)
        }



def display_results(result):
    """Print search results in a readable format."""

    print("\n" + "=" * 60)
    print("AIR QUALITY KNOWLEDGE SEARCH")
    print("=" * 60)

    print(f"\nStatus: {result['status']}")

    if result["status"] == "error":
        print(f"\nError: {result['message']}")
        return

    if not result["results"]:
        print("\nNo relevant passages found.")
        return

    for i, item in enumerate(result["results"], start=1):
        print(f"\nRESULT {i}")
        print("-" * 60)
        print(f"Source: {item['source']}")
        print("\nRelevant passage:")
        print(item["text"].strip())

    print("\n" + "=" * 60)
    print("Search completed.")
    print("=" * 60)


# ============================================================
# USAGE
# ============================================================
#
# 1. For teammates and LangGraph:
#
#    from vector_tool.search_docs import search_docs
#
#    result = search_docs("What causes air pollution?", k=3)
#
#    Returns the original dictionary. Nothing changes in the
#    integration contract.
#
# 2. For manually testing in the terminal:
#
#    python -m vector_tool.search_docs
#
#    This starts an interactive search and displays formatted
#    results.

if __name__ == "__main__":
    query = input("Enter your search question: ")
    result = search_docs(query, k=3)
    display_results(result)
