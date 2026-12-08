# Air Quality Advisor (Project 10)

An Agentic AI environmental assistant built with **LangGraph** and **Ollama** (`qwen2.5:3b`). It dynamically selects from three independent tools—an **ML PM2.5 regression model**, a **ChromaDB vector knowledge base**, and a **Neo4j knowledge graph**—inside a bounded loop of up to **5 iterations**.

## Project Structure & Team Ownership

| Path | Owner | Description |
|---|---|---|
| `ml_tool/` | ML team | PM2.5 regression model (`train.py`, `predict.py`, `models/pm25_model.joblib`) |
| `vector_tool/` | wisal | ChromaDB document index (`build_index.py`, `search_docs.py`, `docs/*.txt`) |
| `graph_tool/` | Graph team | Neo4j knowledge graph setup (`setup_graph.py`) and parameterized queries (`query_graph.py`) |
| `agent/` | Agent team | LangChain tool wrappers (`tools.py`) and LangGraph workflow (`graph.py`) |
| `main.py` | CLI | Interactive command-line interface with automatic `.jsonl` session logging |
| `docs/` | Docs | System architecture and Neo4j schema diagrams ([docs/architecture.md](docs/architecture.md)) |
| `logs/` | Testing | Standalone tool test logs and full agent session logs |

## Tool Contract

Every tool returns a structured JSON/dict response with a `status` key:
- Success: `{"status": "ok", ...}`
- Error: `{"status": "error", "message": "..."}`

Tools validate inputs and catch exceptions internally so the agent loop never crashes.

## Installation

1. **Create and activate a virtual environment** (Python 3.12+ recommended):
   ```powershell
   uv venv
   .\.venv\Scripts\Activate.ps1
   ```
   *(Or use `python -m venv .venv`.)*

2. **Install dependencies:**
   ```powershell
   uv pip install -r requirements.txt
   ```
   *(Note: `scikit-learn==1.7.2` is pinned to match the saved `pm25_model.joblib` artifact.)*

3. **Configure environment variables:**
   ```powershell
   Copy-Item .env.example .env
   ```
   Fill in your Neo4j and Ollama settings in `.env` (never commit `.env`):
   ```env
   NEO4J_URI=neo4j+s://<your-instance>.databases.neo4j.io
   NEO4J_USER=<your-username>
   NEO4J_PASSWORD=<your-password>
   NEO4J_DATABASE=<your-database>
   OLLAMA_MODEL=qwen2.5:3b
   OLLAMA_BASE_URL=http://localhost:11434
   ```
   *(If your network/antivirus uses a self-signed TLS proxy with AuraDB, use `neo4j+ssc://` for `NEO4J_URI`.)*

## Setup Per Tool

1. **ML Regression Tool (`ml_tool/`):**
   - The trained model is already saved at `ml_tool/models/pm25_model.joblib`.
   - To retrain from scratch: download the Beijing Multi-Site Air-Quality dataset into `ml_tool/data/PRSA_Data_20130301-20170228`, then run `python ml_tool/train.py`.
   - Standalone test: `python -m ml_tool.predict`

2. **ChromaDB Vector Tool (`vector_tool/`):**
   - Source documents live in `vector_tool/docs/` (6 air quality and health guidance `.txt` files).
   - Build the local persistent ChromaDB index once after cloning (requires internet on first run to download `all-MiniLM-L6-v2`):
     ```powershell
     python -m vector_tool.build_index
     ```
   - This creates `vector_tool/chroma_db/` (local artifact, gitignored).
   - Standalone test: `python -m vector_tool.search_docs`

3. **Neo4j Graph Tool (`graph_tool/`):**
   - Create a free Neo4j AuraDB instance at https://console.neo4j.io (or run Neo4j locally via Docker) and set `NEO4J_URI`, `NEO4J_USER`, `NEO4J_PASSWORD`, and `NEO4J_DATABASE` in `.env`.
   - Populate the knowledge graph (safe to re-run; uses uniqueness constraints and `MERGE`):
     ```powershell
     python -m graph_tool.setup_graph
     ```
     This loads **27 nodes** (`PollutionCategory`, `Activity`, `EnvironmentalCondition`, `Recommendation`) and **58 relationships** (`SAFE_WHEN`, `CAUTION_WHEN`, `NOT_RECOMMENDED_WHEN`, `HAS_RECOMMENDATION`).
   - Standalone test: `python -m graph_tool.query_graph`

4. **Local LLM (Ollama):**
   - Install [Ollama](https://ollama.com/) and pull the configured model:
     ```powershell
     ollama pull qwen2.5:3b
     ```
   - Ensure Ollama is running locally (`http://localhost:11434`). To switch models later, update `OLLAMA_MODEL` in `.env`.

## Running the Agent

```powershell
python main.py
```

Example questions:
- *"What are the main health effects of PM2.5 and how can I protect myself?"*
- *"I want to go jogging at 7 AM in July when temp is 30, pressure is 1005, dew_point is 15, rain is 0, and wind_speed is 1.2. Is it safe and what alternatives do I have?"*
- *"Should I go cycling in the morning (hour 7, temp 20, pressure 1012, dew_point 12, rain 0, wind_speed 4.5, month 5) or in the evening (hour 19, temp 28, pressure 1004, dew_point 18, rain 0, wind_speed 0.8, month 5)?"*

## Architecture

See [docs/architecture.md](docs/architecture.md) for the full LangGraph workflow diagram, state schema, and Neo4j graph model.

## Test Logs

- Standalone tool test logs:
  - [logs/ml_tool_test.txt](logs/ml_tool_test.txt)
  - [logs/vector_tool_test.txt](logs/vector_tool_test.txt)
  - [logs/graph_tool_test.txt](logs/graph_tool_test.txt)
- Full agent session logs:
  - [logs/agent_test_session.jsonl](logs/agent_test_session.jsonl) (4-scenario verification suite)
  - Interactive runs via `python main.py` automatically append new `logs/session_YYYYMMDD_HHMMSS.jsonl` files.

## Setup notes for a new computer

Git carries the code and the trained model only. On a new computer you must also:

1. Install Python packages: `pip install -r requirements.txt`
2. Create your own `.env` from `.env.example` and fill in your Neo4j and Ollama values. Never commit `.env`.
3. Install [Ollama](https://ollama.com/) and run `ollama pull qwen2.5:3b` (about 2 GB).
4. Build the vector index once: `python -m vector_tool.build_index` (downloads a ~79 MB embedding model on first run).
5. Fill the Neo4j graph once: `python -m graph_tool.setup_graph`.
6. Run everything from the **project root folder**, using `python main.py` (or `python -m ...` for the tool modules).

`LLM_API_KEY` in `.env.example` is not used: the Ollama model runs locally and needs no key.

## Troubleshooting

| Problem | Cause and fix |
|---|---|
| `git` or `ollama` "is not recognized" right after installing | The terminal was open during the install. Close it completely (and VS Code) and open a new one. |
| `python: can't open file ... Invalid argument` when pressing VS Code's Run button | The Run button built a path with extra quotes. Run `python main.py` from the terminal instead. |
| `ServiceUnavailable ... localhost:7687 ... refused` | `.env` still has the default Neo4j address. Create a free Neo4j AuraDB instance at console.neo4j.io and copy its URI, user, password and database name into `.env`. |
| Neo4j certificate / SSL error | Use `neo4j+ssc://` instead of `neo4j+s://` in `NEO4J_URI` (happens on networks with a TLS proxy or antivirus). |
| Neo4j cannot connect later | Free AuraDB instances can pause when unused. Resume the instance in the Neo4j console. |
| `Function must have a docstring` | The docstrings in `agent/tools.py` were deleted. The `@tool` decorator needs them, and the LLM reads them to learn how to use each tool. Do not remove them. |
| `I could not reach the local LLM (Ollama)` | Ollama is not running or the model is not downloaded. Start Ollama and run `ollama pull qwen2.5:3b`. |
| `search_docs` says the collection does not exist | The vector index has not been built on this computer. Run `python -m vector_tool.build_index`. |
| The first answer is slow | Ollama loads the model into memory on the first question. Warm it up with `ollama run qwen2.5:3b "hi"` before the demo. Later answers are faster. |

## Known limitations

- The local 3B model can occasionally pick an odd tool or add general advice that is not in the tool results. The prompt and a code check against invented weather values reduce this.
- The ML model (R² about 0.59) is trained on Beijing data and is a demonstration, not a real forecast.
- PM2.5 categories are simplified US EPA-style breakpoints.
- Each question is handled independently (no memory between questions).
- Predictions need the weather values from the user; the agent asks for any that are missing.

## Optional graphical interface

A browser chat window with example questions and a weather-values form:

```
pip install streamlit
streamlit run app.py
```

It uses the same `run_agent()` as `main.py`, so the LLM still chooses the tools. Any typed question works; the sidebar only saves typing. Tick "Add these values to the question I type" to append the sidebar weather values to your question. GUI sessions are saved to `logs/gui_session_*.jsonl`.