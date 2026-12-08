from decimal import Decimal

import pytest
from evaluation import (
    bootstrap_accuracy_interval,
    build_messages,
    cohen_kappa,
    is_correct_response,
    paired_sign_test,
    parse_final_number,
    parse_gold_number,
)


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        ("Steps are 2 and 3.\nFinal answer: 1,234", Decimal("1234")),
        ("Final answer: -18", Decimal("-18")),
        ("Final answer: 3.50", Decimal("3.50")),
    ],
)
def test_extracts_one_final_numeric_answer(response, expected):
    assert parse_final_number(response) == expected


@pytest.mark.parametrize(
    "response",
    [
        "",
        "The answer is 42.",
        "Final answer: 42 and some text",
        "Final answer: 42\nMore text",
        "Final answer: 42\nFinal answer: 42",
        "Final answer: 1,23",
    ],
)
def test_rejects_missing_ambiguous_or_malformed_final_answer(response):
    assert parse_final_number(response) is None


def test_compares_numeric_values_not_string_formatting():
    assert is_correct_response("Final answer: 1,200", "1200")
    assert not is_correct_response("Final answer: 12", "1200")


def test_rejects_non_numeric_gold_answer():
    with pytest.raises(ValueError, match="Invalid numeric"):
        parse_gold_number("twelve")


def test_builds_identical_system_instruction_for_each_question():
    first = build_messages("Question one")
    second = build_messages("Question two")
    assert first[0] == second[0]
    assert first[1]["content"] == "Question one"


def test_paired_sign_test_ignores_ties_and_reports_exact_result():
    result = paired_sign_test(
        [True, True, False, False],
        [False, True, True, False],
    )
    assert result["left_only_correct"] == 1
    assert result["right_only_correct"] == 1
    assert result["discordant_questions"] == 2
    assert result["p_value"] == 1.0


def test_paired_sign_test_detects_consistent_wins():
    result = paired_sign_test([True] * 6, [False] * 6)
    assert result["p_value"] == pytest.approx(0.03125)


def test_bootstrap_interval_handles_perfect_accuracy():
    assert bootstrap_accuracy_interval([True] * 20) == (1.0, 1.0)


def test_cohen_kappa_is_one_for_identical_ratings():
    ratings = [True, False, True, False]
    assert cohen_kappa(ratings, ratings) == 1.0
