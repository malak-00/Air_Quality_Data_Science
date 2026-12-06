# Air Quality Advisor — System Architecture (Project 10)

This diagram illustrates the **LangGraph** agent workflow, its state and conditional routing (capped at 5 iterations), and how it dynamically interacts with the three independent tools: **ML Regression**, **ChromaDB**, and **Neo4j**.

## LangGraph Workflow & Tool Connections

```mermaid
flowchart TD
    User["User (CLI: main.py)"] -->|question| Start((START))
    Start --> LLM["LLM Node (Ollama / ChatOllama)\n- Reads messages & tool results\n- Increments iteration counter\n- Chooses tool call, clarification, or final answer"]

    LLM -->|has tool_calls| ToolNode["Tool Node\n- Executes selected tool(s)\n- Handles invalid inputs & errors safely\n- Logs iteration & returns JSON ToolMessage"]
    LLM -->|no tool_calls (early stop)| End((END))

    ToolNode --> Check{"iterations < 5 ?"}
    Check -->|Yes| LLM
    Check -->|No (limit reached)| Finalize["Finalize Node (LLM without tools)\n- Summarizes what was found\n- States what remains unresolved"]
    Finalize --> End

    End -->|"answer, iterations, log"| User
    User -->|saves session| Logs[("logs/*.jsonl")]

    subgraph Tools ["Independent Phase 1 Tools (agent/tools.py)"]
        direction LR
        ML["ML Regression Tool\n(ml_tool/predict.py)\nscikit-learn joblib model\n-> PM2.5 (ug/m3)"]
        Vector["Vector DB Tool\n(vector_tool/search_docs.py)\nChromaDB + MiniLM embeddings\n-> Health & AQI passages"]
        Graph["Graph DB Tool\n(graph_tool/query_graph.py)\nNeo4j AuraDB (Cypher)\n-> Categories, activity safety,\nalternatives & advice"]
    end

    ToolNode -.->|predict_pm25| ML
    ToolNode -.->|search_docs| Vector
    ToolNode -.->|query_graph| Graph
```

## Graph State (`AgentState` in `agent/graph.py`)

| Field | Type | Purpose |
|---|---|---|
| `messages` | `list[BaseMessage]` | Full conversation history (`SystemMessage`, `HumanMessage`, `AIMessage`, `ToolMessage`) |
| `tool_results` | `list[dict]` | Structured record of every tool call and parsed JSON output |
| `iterations` | `int` | Current iteration counter (`0` to `MAX_ITERATIONS = 5`) |
| `log` | `list[dict]` | Per-iteration trace (`iteration`, `action`, `tool_input`, `tool_output`) printed by `main.py` and saved to `logs/` |

## Neo4j Knowledge Graph Schema (`graph_tool/setup_graph.py`)

```mermaid
flowchart LR
    A["Activity\n(walking, jogging, cycling,\noutdoor_picnic, outdoor_sports,\nindoor_exercise)"]
    C["PollutionCategory\n(Good, Moderate,\nUnhealthy for Sensitive Groups,\nUnhealthy, Very Unhealthy, Hazardous)"]
    E["EnvironmentalCondition\n(calm_wind, high_wind, rain,\nhigh_humidity, extreme_heat)"]
    R["Recommendation\n(audience, text)"]

    A -->|SAFE_WHEN| C
    A -->|CAUTION_WHEN| C
    A -->|NOT_RECOMMENDED_WHEN| C
    C -->|HAS_RECOMMENDATION| R
    E -->|HAS_RECOMMENDATION| R
```
