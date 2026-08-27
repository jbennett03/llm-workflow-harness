"""Structured observability for the orchestration pipeline.

Every model call is logged with its prompt, latency, and outcome so that
slow steps, expensive runs, and recurring failure modes can be queried
after the fact instead of only being visible at request time.
"""

from __future__ import annotations

import json
import logging
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from typing import Iterator, Optional

from src.config import settings

logger = logging.getLogger("llm_harness")
logging.basicConfig(level=settings.log_level)


@dataclass
class StepLog:
    step_name: str
    model: Optional[str] = None
    prompt_preview: Optional[str] = None
    latency_ms: Optional[float] = None
    estimated_cost_usd: Optional[float] = None
    failure_mode: Optional[str] = None

    def emit(self) -> None:
        logger.info(json.dumps(asdict(self)))


@contextmanager
def track_step(step_name: str, prompt: str, model: str) -> Iterator[StepLog]:
    """Context manager that times a step and logs prompt + latency + outcome.

    Usage:
        with track_step("planner", prompt, model_name) as step:
            result = call_model(prompt)
            step.estimated_cost_usd = estimate_cost(result)
    """
    start = time.perf_counter()
    step = StepLog(
        step_name=step_name,
        model=model,
        prompt_preview=prompt[:200],
    )
    try:
        yield step
    except Exception as exc:  # noqa: BLE001 - intentionally broad, this is a failure-capture boundary
        step.failure_mode = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        step.latency_ms = round((time.perf_counter() - start) * 1000, 2)
        step.emit()


def estimate_cost_usd(prompt_tokens: int, completion_tokens: int, cost_per_1k: float = 0.15) -> float:
    """Rough cost estimate; swap in real provider pricing as needed."""
    total_tokens = prompt_tokens + completion_tokens
    return round((total_tokens / 1000) * cost_per_1k, 6)
