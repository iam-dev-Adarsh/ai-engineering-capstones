from common import (
    FEW_SHOT_INTENTS,
    build_classification_messages,
    build_prompt_completion,
    build_system_prompt,
    is_exact_match,
    select_few_shot_examples,
)


def test_system_prompt_lists_every_label_verbatim() -> None:
    labels = ["activate_my_card", "Refund_not_showing_up", "reverted_card_payment?"]

    prompt = build_system_prompt(labels)

    for label in labels:
        assert f"- {label}" in prompt


def test_five_shot_messages_use_training_examples_before_query() -> None:
    labels = list(FEW_SHOT_INTENTS)
    train = [
        {"text": f"example for {label}", "label": label_id}
        for label_id, label in enumerate(labels)
    ]
    examples = select_few_shot_examples(train, labels)

    messages = build_classification_messages("current query", labels, examples)

    assert len(examples) == 5
    assert len(messages) == 12
    assert messages[-1] == {"role": "user", "content": "current query"}
    assert messages[-2]["role"] == "assistant"


def test_prompt_completion_keeps_label_in_assistant_reply() -> None:
    labels = ["activate_my_card"]

    example = build_prompt_completion("Please activate my card.", labels[0], labels)

    assert example["prompt"][-1] == {
        "role": "user",
        "content": "Please activate my card.",
    }
    assert example["completion"] == [{"role": "assistant", "content": labels[0]}]


def test_exact_match_only_ignores_outer_whitespace() -> None:
    assert is_exact_match(" activate_my_card\n", "activate_my_card")
    assert not is_exact_match("activate_my_card because...", "activate_my_card")
    assert not is_exact_match("Activate_my_card", "activate_my_card")
