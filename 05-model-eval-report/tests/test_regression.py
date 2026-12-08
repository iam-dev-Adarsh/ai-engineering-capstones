import json
from decimal import Decimal
from pathlib import Path

from evaluation import is_correct_response

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "gsm8k_regression.json"


def test_checker_regression_on_20_fixed_gsm8k_questions():
    cases = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    assert len(cases) == 20

    for case in cases:
        assert case["question"].strip()
        gold = Decimal(case["gold_answer"])
        correct_response = (
            f"Question: {case['question']}\n"
            f"Reasoning omitted in checker fixture.\nFinal answer: {gold}"
        )
        incorrect_response = (
            f"Reasoning omitted in checker fixture.\n"
            f"Final answer: {format(gold + 1, 'f')}"
        )
        assert is_correct_response(correct_response, case["gold_answer"])
        assert not is_correct_response(incorrect_response, case["gold_answer"])
