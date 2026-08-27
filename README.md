# LLM Workflow Orchestration & Evaluation Harness

A multi-agent LLM orchestration system built with **LangGraph** and **LangChain**, wrapped in a **FastAPI** service, backed by **PostgreSQL**, with a built-in evaluation harness and production observability.

This project demonstrates:
- Multi-agent orchestration with LangGraph (planner → worker → critic style graph)
- Multi-model support (swap between OpenAI, Anthropic, or any LangChain-compatible chat model)
- An evaluation harness with rubric-based scoring and golden-dataset regression testing
- Latency + cost tracking with response caching to cut redundant model calls
- Structured observability: prompt logging, latency tracking, and failure-mode capture
- A REST API for running workflows and pulling evaluation reports

## Architecture

```
Client ─▶ FastAPI (src/api) ─▶ LangGraph orchestrator (src/agents/graph.py)
                                     │
                    ┌────────────────┼────────────────┐
                    ▼                ▼                ▼
               Planner agent    Worker agent     Critic agent
                    │                │                │
                    └────────── Model router ─────────┘
                               (src/agents/models.py)
                                     │
                     ┌───────────────┼───────────────┐
                     ▼               ▼               ▼
                Response cache   Prompt/latency   PostgreSQL
              (src/cache.py)     logger (src/     (run history,
                                 logging_utils.py)  eval results)
```

Evaluation harness (`src/evaluation/harness.py`) replays a golden dataset of prompts through the graph, scores each output against a rubric, and produces a pass/fail report you can run in CI to catch regressions before they reach production.

## Project layout

```
llm-workflow-harness/
├── src/
│   ├── config.py            # env-driven settings
│   ├── db.py                 # SQLAlchemy models + session
│   ├── cache.py               # TTL response cache
│   ├── logging_utils.py       # structured prompt/latency/failure logging
│   ├── agents/
│   │   ├── models.py          # model router (multi-model orchestration)
│   │   └── graph.py           # LangGraph multi-agent workflow
│   ├── api/
│   │   ├── main.py            # FastAPI app + routes
│   │   └── schemas.py         # request/response models
│   └── evaluation/
│       ├── harness.py         # golden dataset runner + rubric scoring
│       ├── rubrics.py         # scoring rubrics
│       └── golden_dataset.json
├── tests/
│   ├── test_api.py
│   ├── test_cache.py
│   └── test_evaluation.py
├── requirements.txt
├── .env.example
└── README.md
```

## Getting started

### 1. Clone and install

```bash
git clone https://github.com/<your-username>/llm-workflow-harness.git
cd llm-workflow-harness
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure environment

```bash
cp .env.example .env
# then fill in OPENAI_API_KEY and DATABASE_URL
```

The system runs in **mock mode** automatically if no API key is set, which is useful for running tests or exploring the code without any credentials.

### 3. Run PostgreSQL (optional, for run history + eval persistence)

```bash
docker run --name llm-harness-db -e POSTGRES_PASSWORD=postgres -e POSTGRES_DB=llm_harness -p 5432:5432 -d postgres:16
```

### 4. Start the API

```bash
uvicorn src.api.main:app --reload
```

Visit `http://localhost:8000/docs` for interactive API docs.

### 5. Run the evaluation harness

```bash
python -m src.evaluation.harness
```

This replays `golden_dataset.json` through the orchestration graph, scores each response with the configured rubric, and prints a pass/fail summary. Wire this into CI (see `.github/workflows/ci.yml`) to catch quality regressions on every change.

> **Note:** In mock mode (no `OPENAI_API_KEY` set), responses are deterministic placeholders, so the rubric will correctly report 0/3 passing — that's expected and confirms the harness is scoring real content, not just checking that *something* came back. Set a real API key to see the rubric score actual model output.

### 6. Run tests

```bash
pytest
```

## API overview

| Method | Path              | Description                                  |
|--------|-------------------|-----------------------------------------------|
| POST   | `/workflows/run`  | Run a prompt through the multi-agent graph     |
| GET    | `/workflows/{id}` | Fetch a past run, including latency and cost   |
| POST   | `/evaluation/run`  | Run the golden-dataset evaluation harness      |
| GET    | `/health`          | Health check                                   |

## Observability

Every workflow run logs, per step:
- prompt + response (truncated for storage)
- model used
- latency (ms)
- estimated token cost
- failure mode, if the step errored or was flagged by the critic agent

Logs are written as structured JSON (see `src/logging_utils.py`) and persisted to PostgreSQL when a database is configured, so you can query for slow steps, expensive runs, or recurring failure patterns.

## License

MIT — see `LICENSE`.
