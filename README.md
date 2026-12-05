# Air Quality Advisor (Project 10)

A LangGraph agent that answers air quality questions by choosing between
three tools: an ML regression model (PM2.5), a ChromaDB document search,
and a Neo4j graph. Maximum 5 agent iterations per question.

## Team ownership

| Folder         | Owner | What it contains                                   |
|----------------|-------|----------------------------------------------------|
| `ml_tool/`     |       | PM2.5 regression: `train.py`, `predict.py`         |
| `vector_tool/` | wisal | ChromaDB index + `search_docs()`                   |
| `graph_tool/`  |       | Neo4j setup + `query_graph()`                      |
| `agent/`       |       | LangGraph workflow (`graph.py`, `tools.py`)        |
| `main.py`      |       | Command-line interface                             |
| `docs/`        |       | Architecture diagram                               |
| `logs/`        |       | Test logs (agent runs)                             |

## Tool contract

Every tool returns a dict: `{"status": "ok", ...}` or
`{"status": "error", "message": "..."}`. Tools never raise errors.

## Installation

```
pip install -r requirements.txt
copy .env.example .env      # then fill in your values
```

## Setup per tool

1. **ML:** download the Beijing Multi-Site Air-Quality dataset into
   `ml_tool/data/PRSA_Data_20130301-20170228`, then `cd ml_tool` and run
   `python train.py`.
2. **ChromaDB:**
   - The knowledge-base documents are stored in `vector_tool/docs/`.
   - After installing the project dependencies, build the local ChromaDB database by running the following command from the project root:

   ```bash
   python -m vector_tool.build_index
   ```

   - This command loads the text documents, splits them into overlapping chunks, generates embeddings using ChromaDB's default embedding model (`all-MiniLM-L6-v2`), and stores them in a persistent collection named `air_quality_knowledge`.
   - The generated database is saved in `vector_tool/chroma_db/`.
   - **Important:** The generated `chroma_db/` folder is not required in the GitHub repository. Each team member must run the build command once after cloning the repository to generate their own local database. An internet connection is required for the initial embedding-model download.
   - The agent accesses the knowledge base through `search_docs(query, k=3)` in `vector_tool/search_docs.py`. The function returns relevant text passages with their source filenames.
3. **Neo4j:** _(owner: add steps)_

## Run

```
python main.py
```

## Architecture

_(add diagram to `docs/`)_

## Test logs

Saved automatically to `logs/` for every session.
