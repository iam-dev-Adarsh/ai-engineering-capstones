from __future__ import annotations

import json
import re
from enum import Enum
from typing import Any

from ollama import Client
from pydantic import BaseModel, ConfigDict, Field, create_model

OPTIONS = {"temperature": 0, "seed": 417, "num_ctx": 4096, "num_predict": 160}
ORDER_ID_PATTERN = re.compile(r"ORD-\d{5}")

GET_ORDER_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "get_order",
        "description": (
            "Read-only lookup of a synthetic order. Call only when the customer "
            "asks for order-specific information and provides an order number."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "order_id": {
                    "type": "string",
                    "description": "The order number from the customer's message.",
                    "pattern": r"^ORD-\d{5}$",
                },
            },
            "required": ["order_id"],
        },
    },
}
EXAMPLE_REPLIES = {
    "track_order": "I can check the delivery estimate for that order.",
    "cancel_order": "I can help with your cancellation question.",
    "check_invoice": "You can find invoice details in your account's billing section.",
}


def build_response_model(intents: list[str]) -> type[BaseModel]:
    if len(intents) != 27 or len(set(intents)) != 27:
        raise ValueError("The response schema requires 27 unique intents")
    intent_enum = Enum(
        "SupportIntent",
        {f"INTENT_{index}": value for index, value in enumerate(intents)},
        type=str,
    )
    return create_model(
        "SupportResponse",
        __config__=ConfigDict(extra="forbid", use_enum_values=True),
        intent=(intent_enum, Field(description="The customer's single best-fit intent.")),
        order_number=(
            str | None,
            Field(
                pattern=r"^ORD-\d{5}$",
                description=(
                    "Synthetic order number in the message, or null when absent."
                ),
            ),
        ),
        reply=(
            str,
            Field(
                min_length=1,
                pattern=r"^[^\r\n]+$",
                description="A single-line customer-facing reply.",
            ),
        ),
    )


def prompt_sections(
    intents: list[str],
    include_tone: bool = True,
    include_tool_instruction: bool = False,
) -> dict[str, str]:
    sections = {
        "rules": (
            "Classify the customer's message using its main request. Extract an "
            "order number only when the current message contains an exact ID in the "
            "form ORD-12345; treat invoice, bill, account, and payment numbers as "
            "null. Do not invent order facts or claim a lookup succeeded without "
            "its result."
        ),
        "allowed_intents": "Allowed intents: " + ", ".join(intents) + ".",
        "output_instructions": (
            "Return only one JSON object with exactly these keys: intent, "
            "order_number, reply. The intent must be one allowed value; "
            "order_number must be an ORD-12345 ID from this message or null; "
            "reply must be one line."
        ),
    }
    if include_tone:
        sections["tone"] = (
            "Keep the reply concise, courteous, and neutral. Do not promise an "
            "action that the support desk has not taken."
        )
    if include_tool_instruction:
        sections["tool_rule"] = (
            "For order status, tracking, delivery ETA, or order-specific cancellation "
            "or refund questions, call get_order only when the current customer message "
            "contains an exact ID in the form ORD-12345. Use that exact ID; never infer "
            "or reuse an ID from another message. The lookup is mandatory when such an "
            "ID is present. Do not answer before receiving its result."
        )
    return sections


def system_prompt(sections: dict[str, str]) -> str:
    return "\n\n".join(sections.values())


def select_examples(
    tuning_rows: list[dict[str, Any]], preferred_intents: tuple[str, ...] = ()
) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    seen: set[int] = set()
    for intent in preferred_intents:
        match = next(
            (row for row in tuning_rows if row["intent"] == intent), None
        )
        if match is not None and match["source_row"] not in seen:
            selected.append(match)
            seen.add(match["source_row"])
        if len(selected) == 3:
            return selected
    for row in tuning_rows:
        if row["source_row"] not in seen:
            selected.append(row)
            seen.add(row["source_row"])
        if len(selected) == 3:
            break
    if len(selected) != 3:
        raise ValueError("Three tuning examples are required")
    return selected


def example_messages(rows: list[dict[str, Any]]) -> list[dict[str, str]]:
    messages: list[dict[str, str]] = []
    for row in rows:
        expected = {
            "intent": row["intent"],
            "order_number": row["order_number"],
            "reply": EXAMPLE_REPLIES.get(
                row["intent"], "I can help with that support request."
            ),
        }
        messages.extend(
            [
                {"role": "user", "content": row["instruction"]},
                {
                    "role": "assistant",
                    "content": json.dumps(expected, ensure_ascii=False),
                },
            ]
        )
    return messages


def reverse_example_order(
    messages: list[dict[str, str]],
) -> list[dict[str, str]]:
    if len(messages) % 2:
        raise ValueError("Few-shot messages must contain complete user/assistant pairs")
    pairs = [messages[index : index + 2] for index in range(0, len(messages), 2)]
    if any(pair[0]["role"] != "user" or pair[1]["role"] != "assistant" for pair in pairs):
        raise ValueError("Each few-shot pair must be user followed by assistant")
    return [message for pair in reversed(pairs) for message in pair]


def lookup_order(order_id: str, orders: dict[str, dict[str, str]]) -> dict[str, Any]:
    if not ORDER_ID_PATTERN.fullmatch(order_id):
        return {"found": False, "reason": "invalid_order_id"}
    order = orders.get(order_id)
    if order is None:
        return {"found": False, "reason": "order_not_found"}
    return {"found": True, "order_id": order_id, **order}


def order_tool_result(
    order_id: object, user_message: str, orders: dict[str, dict[str, str]]
) -> dict[str, Any]:
    if not isinstance(order_id, str):
        return {"found": False, "reason": "missing_order_id"}
    match = ORDER_ID_PATTERN.search(user_message)
    if match is None:
        return {"found": False, "reason": "no_order_id_in_current_message"}
    if order_id != match.group(0):
        return {"found": False, "reason": "order_id_does_not_match_current_message"}
    return lookup_order(order_id, orders)


def order_tool_available(user_message: str) -> bool:
    return ORDER_ID_PATTERN.search(user_message) is not None


def chat(
    client: Client,
    model: str,
    messages: list[Any],
    format_spec: str | dict[str, Any] | None = None,
    tools: list[dict[str, Any]] | None = None,
) -> Any:
    request: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "options": OPTIONS,
        "keep_alive": "30m",
    }
    if format_spec is not None:
        request["format"] = format_spec
    if tools is not None:
        request["tools"] = tools
    return client.chat(**request)


def run_tool_turn(
    client: Client,
    model: str,
    messages: list[Any],
    schema: dict[str, Any],
    orders: dict[str, dict[str, str]],
    user_message: str,
) -> tuple[Any, list[dict[str, Any]], int]:
    response = chat(
        client,
        model,
        messages,
        tools=[GET_ORDER_TOOL] if order_tool_available(user_message) else None,
    )
    prompt_tokens = response.prompt_eval_count
    outcomes: list[dict[str, Any]] = []
    tool_calls = response.message.tool_calls or []
    if tool_calls:
        messages.append(response.message)
    for call in tool_calls:
        name = call.function.name
        arguments = call.function.arguments
        order_id = arguments.get("order_id") if isinstance(arguments, dict) else None
        if name == "get_order" and isinstance(order_id, str):
            result = order_tool_result(order_id, user_message, orders)
        else:
            result = {"found": False, "reason": "unsupported_or_invalid_tool_call"}
        outcomes.append({"name": name, "order_id": order_id, "result": result})
        messages.append(
            {
                "role": "tool",
                "tool_name": name,
                "content": json.dumps(result, ensure_ascii=False),
            }
        )
    response = chat(client, model, messages, format_spec=schema)
    prompt_tokens += response.prompt_eval_count
    return response, outcomes, prompt_tokens


def count_raw_tokens(client: Client, model: str, text: str) -> int:
    if not text:
        return 0
    response = client.generate(
        model=model,
        prompt=text,
        raw=True,
        options={"temperature": 0, "num_predict": 1},
        keep_alive="30m",
    )
    return response.prompt_eval_count
