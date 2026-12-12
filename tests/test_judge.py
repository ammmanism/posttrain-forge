"""Cohen's kappa fixtures and position-swap debiasing behavior."""

from __future__ import annotations

import pytest

from posttrain_forge.eval.judge import (
    JudgeValidationError,
    MockRubricJudge,
    OpenAICompatibleJudge,
    cohens_kappa,
    debiased_compare,
    evaluate_position_swap,
    parse_judge_letter,
    validate_judge,
)


def test_kappa_perfect_agreement() -> None:
    labels = ["A", "B", "A", "tie", "B"]
    assert cohens_kappa(labels, labels) == 1.0


def test_kappa_chance_agreement_is_zero() -> None:
    y_true = [0, 0, 1, 1]
    y_pred = [0, 1, 0, 1]  # po = 0.5, pe = 0.5 -> kappa 0
    assert cohens_kappa(y_true, y_pred) == pytest.approx(0.0)


def test_validate_judge_fails_below_threshold() -> None:
    with pytest.raises(JudgeValidationError, match="kappa"):
        validate_judge([0, 0, 1, 1], [0, 1, 0, 1])
    labels = [0, 0, 1, 1]
    assert validate_judge(labels, labels) == 1.0


def test_position_swap_bias_detected_and_tied() -> None:
    biased = MockRubricJudge(quality_keywords=["correct", "detailed"], position_bias=10.0)
    verdict = debiased_compare(biased, "q", "correct", "correct detailed thorough")
    assert verdict.position_flipped is True
    assert verdict.winner == "tie"


def test_unbiased_judge_consistent_winner_no_flip() -> None:
    judge = MockRubricJudge(quality_keywords=["correct", "detailed"])
    verdict = debiased_compare(judge, "q", "correct", "correct detailed thorough")
    assert verdict.position_flipped is False
    assert verdict.winner == "B"
    report = evaluate_position_swap(
        judge,
        [
            ("q", "correct", "correct detailed thorough"),
            ("q2", "correct detailed", "correct"),
        ],
    )
    assert report.position_flip_rate == 0.0
    assert [v.winner for v in report.verdicts] == ["B", "A"]


def test_mock_judge_tie_on_equal_scores() -> None:
    judge = MockRubricJudge(quality_keywords=["x"])
    assert judge.compare("q", "x one", "x two") in ("tie", "first", "second")
    assert debiased_compare(judge, "q", "same", "same").winner == "tie"


def test_http_judge_letter_parsing_and_compare() -> None:
    assert parse_judge_letter("A") == "first"
    assert parse_judge_letter("The better response is B") == "second"
    assert parse_judge_letter("TIE") == "tie"

    judge = OpenAICompatibleJudge(model="mock-model", api_key="test")
    judge._post = lambda payload: "B"  # type: ignore[method-assign]
    assert judge.compare("q", "resp one", "resp two") == "second"
