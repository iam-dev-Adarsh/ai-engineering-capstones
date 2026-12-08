from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from prepare_data import split_rows
from run_benchmark import recommend_prompt_trim
from support_pipeline import (
    build_response_model,
    example_messages,
    lookup_order,
    order_tool_available,
    order_tool_result,
    prompt_sections,
    reverse_example_order,
)

INTENTS = [f"intent_{index}" for index in range(27)]


def test_split_is_deterministic_balanced_and_disjoint() -> None:
    rows = [
        {"source_row": intent_index * 100 + row_index, "intent": intent}
        for intent_index, intent in enumerate(INTENTS)
        for row_index in range(6)
    ]

    tuning, testing, quotas = split_rows(rows)

    assert len(tuning) == len(testing) == 50
    assert {row["source_row"] for row in tuning}.isdisjoint(
        row["source_row"] for row in testing
    )
    assert set(quotas.values()) == {3, 4}
    assert {row["intent"] for row in tuning} == set(INTENTS)
    assert {row["intent"] for row in testing} == set(INTENTS)
    assert split_rows(rows)[:2] == (tuning, testing)


def test_response_schema_enforces_known_intent_and_one_line_reply() -> None:
    response_model = build_response_model(INTENTS)
    valid = '{"intent":"intent_0","order_number":null,"reply":"We can help."}'
    invalid_intent = (
        '{"intent":"unknown","order_number":null,"reply":"We can help."}'
    )
    multiline_reply = (
        '{"intent":"intent_0","order_number":null,"reply":"First line\\nSecond line"}'
    )
    invalid_order_number = (
        '{"intent":"intent_0","order_number":"37777","reply":"We can help."}'
    )

    assert response_model.model_validate_json(valid).intent == "intent_0"
    with pytest.raises(ValueError):
        response_model.model_validate_json(invalid_intent)
    with pytest.raises(ValueError):
        response_model.model_validate_json(multiline_reply)
    with pytest.raises(ValueError):
        response_model.model_validate_json(invalid_order_number)


def test_order_lookup_only_returns_known_synthetic_orders() -> None:
    orders = {"ORD-00042": {"status": "shipped"}}

    assert lookup_order("ORD-00042", orders) == {
        "found": True,
        "order_id": "ORD-00042",
        "status": "shipped",
    }
    assert lookup_order("ORD-99999", orders) == {
        "found": False,
        "reason": "order_not_found",
    }
    assert lookup_order("not-an-order", orders) == {
        "found": False,
        "reason": "invalid_order_id",
    }
    assert order_tool_result(
        "ORD-00042", "Where is order ORD-00042?", orders
    )["found"]
    assert order_tool_result(
        "ORD-00042", "Where is my order?", orders
    ) == {"found": False, "reason": "no_order_id_in_current_message"}
    assert order_tool_result(
        "ORD-00099", "Where is order ORD-00042?", orders
    ) == {
        "found": False,
        "reason": "order_id_does_not_match_current_message",
    }
    assert order_tool_available("Where is order ORD-00042?")
    assert not order_tool_available("Where is invoice #37777?")


def test_reversing_few_shot_examples_preserves_each_chat_pair() -> None:
    messages = [
        {"role": "user", "content": "question 1"},
        {"role": "assistant", "content": "answer 1"},
        {"role": "user", "content": "question 2"},
        {"role": "assistant", "content": "answer 2"},
        {"role": "user", "content": "question 3"},
        {"role": "assistant", "content": "answer 3"},
    ]

    assert reverse_example_order(messages) == [
        {"role": "user", "content": "question 3"},
        {"role": "assistant", "content": "answer 3"},
        {"role": "user", "content": "question 2"},
        {"role": "assistant", "content": "answer 2"},
        {"role": "user", "content": "question 1"},
        {"role": "assistant", "content": "answer 1"},
    ]


def test_few_shot_outputs_are_concise_and_distinguish_invoice_numbers() -> None:
    rows = [
        {
            "intent": "track_order",
            "order_number": "ORD-00042",
            "instruction": "Where is order ORD-00042?",
            "response": "Unused source response",
        },
        {
            "intent": "check_invoice",
            "order_number": None,
            "instruction": "How do I check invoice #37777?",
            "response": "Unused source response",
        },
        {
            "intent": "cancel_order",
            "order_number": "ORD-00043",
            "instruction": "Cancel order ORD-00043",
            "response": "Unused source response",
        },
    ]

    messages = example_messages(rows)

    invoice_output = json.loads(messages[3]["content"])
    assert invoice_output == {
        "intent": "check_invoice",
        "order_number": None,
        "reply": "You can find invoice details in your account's billing section.",
    }


def test_prompt_tone_ablation_removes_only_optional_section() -> None:
    full = prompt_sections(INTENTS)
    trimmed = prompt_sections(INTENTS, include_tone=False)
    with_tool = prompt_sections(INTENTS, include_tool_instruction=True)

    assert "tone" in full
    assert "tone" not in trimmed
    assert {key: value for key, value in full.items() if key != "tone"} == trimmed
    assert "tool_rule" not in full
    assert "get_order" in with_tool["tool_rule"]
    assert "mandatory" in with_tool["tool_rule"]


def test_prompt_trim_removes_only_a_component_with_no_measured_loss() -> None:
    setups = [
        {
            "setup": "schema",
            "parse_rate": 1.0,
            "intent_accuracy": 0.8,
            "mean_prompt_tokens": 100,
        },
        {
            "setup": "schema_without_tone",
            "parse_rate": 1.0,
            "intent_accuracy": 0.8,
            "mean_prompt_tokens": 90,
        },
        {
            "setup": "three_shot_order_a",
            "parse_rate": 1.0,
            "intent_accuracy": 0.82,
            "mean_prompt_tokens": 150,
        },
        {
            "setup": "three_shot_order_b",
            "parse_rate": 1.0,
            "intent_accuracy": 0.82,
            "mean_prompt_tokens": 160,
        },
    ]

    recommendation = recommend_prompt_trim(setups)

    assert recommendation["action"] == "remove"
    assert recommendation["component"] == "optional_tone_guidance"
    assert recommendation["tokens_saved_per_request"] == 10
