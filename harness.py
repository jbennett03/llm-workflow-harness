"""Golden-dataset evaluation harness.

Replays a fixed set of prompts through the orchestration graph, scores
each output against a rubric, and reports pass/fail per case. Run this
in CI on every change to catch quality regressions before they reach
production.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from src.agents.graph import run_workflow
from src.db import EvaluationResult, get_session
from src.evaluation.rubrics import score_case

GOLDEN_DATASET_PATH = Path(__file__).parent / "golden_dataset.json"


@dataclass
class CaseResult:
    case_id: str
    prompt: str
    output: str
    score: float
    passed: bool


def load_golden_dataset() -> list[dict]:
    return json.loads(GOLDEN_DATASET_PATH.read_text())


def run_evaluation(persist: bool = True) -> list[CaseResult]:
    cases = load_golden_dataset()
    results: list[CaseResult] = []

    session = get_session() if persist else None
    try:
        for case in cases:
            state = run_workflow(case["prompt"])
            output = state.get("draft", "")
            score, passed = score_case(output, case["expected_keywords"])
            result = CaseResult(case_id=case["id"], prompt=case["prompt"], output=output, score=score, passed=passed)
            results.append(result)

            if session is not None:
                session.add(
                    EvaluationResult(
                        case_id=result.case_id,
                        prompt=result.prompt,
                        output=result.output,
                        score=result.score,
                        passed="pass" if result.passed else "fail",
                    )
                )
        if session is not None:
            session.commit()
    finally:
        if session is not None:
            session.close()

    return results


def print_report(results: list[CaseResult]) -> None:
    passed = sum(1 for r in results if r.passed)
    print(f"\nEvaluation report: {passed}/{len(results)} cases passed\n" + "-" * 40)
    for r in results:
        status = "PASS" if r.passed else "FAIL"
        print(f"[{status}] {r.case_id}  score={r.score}")
    print("-" * 40)


if __name__ == "__main__":
    from src.db import init_db

    init_db()
    report = run_evaluation()
    print_report(report)
