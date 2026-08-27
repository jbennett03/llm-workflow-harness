"""FastAPI service wrapping the LangGraph orchestration pipeline."""

from __future__ import annotations

import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException

from src.agents.graph import run_workflow
from src.api.schemas import EvaluationSummary, RunRequest, RunResponse
from src.db import WorkflowRun, get_session, init_db
from src.evaluation.harness import run_evaluation


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    yield


app = FastAPI(
    title="LLM Workflow Orchestration & Evaluation Harness",
    description="Multi-agent LangGraph pipeline with an evaluation harness and production observability.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/workflows/run", response_model=RunResponse)
def run(request: RunRequest) -> RunResponse:
    start = time.perf_counter()
    result = run_workflow(request.prompt)
    latency_ms = round((time.perf_counter() - start) * 1000, 2)

    run_id = str(uuid.uuid4())
    session = get_session()
    try:
        record = WorkflowRun(
            id=run_id,
            prompt=request.prompt,
            final_output=result.get("draft", ""),
            model_used=result.get("model_used"),
            latency_ms=latency_ms,
            failure_mode=None if result.get("approved") else "critic_rejected",
        )
        session.add(record)
        session.commit()
    finally:
        session.close()

    return RunResponse(
        id=run_id,
        prompt=request.prompt,
        output=result.get("draft", ""),
        model_used=result.get("model_used"),
        approved=result.get("approved", False),
        retries=result.get("retries", 0),
    )


@app.get("/workflows/{run_id}", response_model=RunResponse)
def get_run(run_id: str) -> RunResponse:
    session = get_session()
    try:
        record = session.get(WorkflowRun, run_id)
        if record is None:
            raise HTTPException(status_code=404, detail="Run not found")
        return RunResponse(
            id=record.id,
            prompt=record.prompt,
            output=record.final_output or "",
            model_used=record.model_used,
            approved=record.failure_mode is None,
            retries=0,
        )
    finally:
        session.close()


@app.post("/evaluation/run", response_model=EvaluationSummary)
def evaluate() -> EvaluationSummary:
    results = run_evaluation()
    passed = sum(1 for r in results if r.passed)
    total = len(results)
    return EvaluationSummary(
        total_cases=total,
        passed=passed,
        failed=total - passed,
        pass_rate=round(passed / total, 3) if total else 0.0,
    )
