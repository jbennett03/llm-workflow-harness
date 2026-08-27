from src.evaluation.rubrics import score_case
from src.evaluation.harness import load_golden_dataset


def test_golden_dataset_loads():
    cases = load_golden_dataset()
    assert len(cases) > 0
    for case in cases:
        assert "prompt" in case
        assert "expected_keywords" in case


def test_score_case_passes_on_keyword_match():
    score, passed = score_case("this uses a queue to decouple services reliably", ["queue", "decouple", "reliab"])
    assert score == 1.0
    assert passed


def test_score_case_fails_on_empty_output():
    score, passed = score_case("", ["queue"])
    assert score == 0.0
    assert not passed
