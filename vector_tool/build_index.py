"""
Builds the ChromaDB knowledge base.

Loads text documents from docs/, splits them into overlapping chunks,
generates embeddings using ChromaDB's default embedding model, and
stores the results in a persistent ChromaDB collection.

Run from the project root:
    python -m vector_tool.build_index
"""
from pathlib import Path
import chromadb

BASE_DIR = Path(__file__).resolve().parent
DOCS_DIR = BASE_DIR / "docs"
DB_DIR = BASE_DIR / "chroma_db"

COLLECTION_NAME = "air_quality_knowledge"


def load_documents():
    documents = []

    for file_path in sorted(DOCS_DIR.glob("*.txt")):
        text = file_path.read_text(encoding="utf-8").strip()

        if text:
            documents.append({
                "text": text,
                "source": file_path.name
            })

    return documents


def chunk_documents(documents, chunk_size=500, overlap=100):
    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("Invalid chunk_size or overlap.")

    chunks = []

    for doc in documents:
        text = doc["text"]
        source = doc["source"]

        start = 0
        chunk_number = 0

        while start < len(text):
            end = start + chunk_size
            chunk_text = text[start:end].strip()

            if chunk_text:
                chunks.append({
                    "id": f"{source}::{chunk_number}",
                    "text": chunk_text,
                    "source": source
                })

            start += chunk_size - overlap
            chunk_number += 1

    return chunks


def build_index():
    documents = load_documents()

    if not documents:
        raise RuntimeError(f"No .txt documents found in {DOCS_DIR}")

    chunks = chunk_documents(documents)

    if not chunks:
        raise RuntimeError("No text chunks were generated.")

    client = chromadb.PersistentClient(path=str(DB_DIR))

    # Recreate the collection to remove outdated chunks.
    try:
        client.delete_collection(name=COLLECTION_NAME)
    except Exception:
        pass

    collection = client.create_collection(name=COLLECTION_NAME)

    collection.add(
        ids=[chunk["id"] for chunk in chunks],
        documents=[chunk["text"] for chunk in chunks],
        metadatas=[
            {"source": chunk["source"]}
            for chunk in chunks
        ]
    )

    print(f"Loaded documents: {len(documents)}")
    print(f"Created chunks: {len(chunks)}")
    print(f"Stored records: {collection.count()}")
    print(f"Database location: {DB_DIR}")


if __name__ == "__main__":
    build_index()