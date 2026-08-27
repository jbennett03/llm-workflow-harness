from pydantic import BaseModel, ConfigDict


class RunRequest(BaseModel):
    prompt: str


class RunResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    id: str
    prompt: str
    output: str
    model_used: str | None = None
    approved: bool | None = None
    retries: int = 0


class EvaluationSummary(BaseModel):
    total_cases: int
    passed: int
    failed: int
    pass_rate: float
