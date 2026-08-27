"""Simple rubric-based scoring for evaluation harness outputs.

Each rubric returns a score between 0 and 1. Real projects would likely
swap in an LLM-as-judge rubric here; this keeps things dependency-free
and deterministic so the harness runs the same way in CI every time.
"""

from __future__ import annotations


def length_rubric(output: str, expected_keywords: list[str]) -> float:
    """Score based on whether the output is non-trivial and on-topic."""
    if not output or len(output.strip()) < 10:
        return 0.0
    hits = sum(1 for kw in expected_keywords if kw.lower() in output.lower())
    return round(hits / len(expected_keywords), 3) if expected_keywords else 1.0


def score_case(output: str, expected_keywords: list[str], min_score: float = 0.5) -> tuple[float, bool]:
    score = length_rubric(output, expected_keywords)
    return score, score >= min_score
