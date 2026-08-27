"""Model router: swap between providers/models and fall back to a mock
model when no API key is configured, so the whole pipeline is runnable
without any credentials (useful for tests, CI, and local exploration).
"""

from __future__ import annotations

from src.cache import response_cache
from src.config import settings
from src.logging_utils import estimate_cost_usd, track_step


class ModelResponse:
    def __init__(self, text: str, prompt_tokens: int, completion_tokens: int, model: str, cached: bool = False):
        self.text = text
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens
        self.model = model
        self.cached = cached
        self.estimated_cost_usd = estimate_cost_usd(prompt_tokens, completion_tokens)


def _mock_complete(prompt: str, model: str) -> ModelResponse:
    """Deterministic mock response, used when no API key is set."""
    text = f"[mock:{model}] response for prompt of length {len(prompt)}"
    return ModelResponse(text=text, prompt_tokens=len(prompt.split()), completion_tokens=12, model=model)


def _real_complete(prompt: str, model: str) -> ModelResponse:
    from langchain_openai import ChatOpenAI

    llm = ChatOpenAI(model=model, api_key=settings.openai_api_key, temperature=0.2)
    result = llm.invoke(prompt)
    usage = getattr(result, "response_metadata", {}).get("token_usage", {})
    return ModelResponse(
        text=result.content,
        prompt_tokens=usage.get("prompt_tokens", len(prompt.split())),
        completion_tokens=usage.get("completion_tokens", 0),
        model=model,
    )


def complete(prompt: str, model: str | None = None, step_name: str = "model_call") -> ModelResponse:
    """Route a prompt to the configured model, using the cache when possible."""
    model = model or settings.openai_model
    cache_key = response_cache.make_key(model, prompt)

    cached_text = response_cache.get(cache_key)
    if cached_text is not None:
        return ModelResponse(text=cached_text, prompt_tokens=0, completion_tokens=0, model=model, cached=True)

    with track_step(step_name, prompt, model) as step:
        response = _mock_complete(prompt, model) if settings.mock_mode else _real_complete(prompt, model)
        step.estimated_cost_usd = response.estimated_cost_usd

    response_cache.set(cache_key, response.text)
    return response


def select_model_for_task(task_type: str) -> str:
    """Simple model-selection policy; extend with real evaluation-driven routing."""
    if task_type == "critic":
        # Route review/critique steps to the secondary model so a single
        # model isn't grading its own work.
        return settings.secondary_model
    return settings.openai_model
