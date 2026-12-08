from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any

from ollama import Client
from prepare_data import DATA_DIR, prepare_data
from pydantic import BaseModel, ValidationError
from support_pipeline import (
    GET_ORDER_TOOL,
    OPTIONS,
    build_response_model,
    chat,
    count_raw_tokens,
    example_messages,
    prompt_sections,
    reverse_example_order,
    run_tool_turn,
    select_examples,
    system_prompt,
)

ROOT = Path(__file__).resolve().parent
ARTIFACTS_DIR = ROOT / "artifacts"
MODEL_DEFAULT = "qwen2.5:3b"
PREFERRED_EXAMPLE_INTENTS = (
    "track_order",
    "cancel_order",
    "check_invoice",
)
ORDER_LOOKUP_INTENTS = {
    "cancel_order",
    "change_order",
    "delivery_period",
    "get_refund",
    "track_order",
    "track_refund",
}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def make_orders(test_rows: list[dict[str, Any]]) -> dict[str, dict[str, str]]:
    statuses = ("processing", "shipped", "delivered")
    delivery_windows = (
        "within 1-2 business days",
        "within 3-5 business days",
        "within 5-7 business days",
    )
    orders: dict[str, dict[str, str]] = {}
    for row in test_rows:
        order_id = row["order_number"]
        if order_id is None:
            continue
        source_row = row["source_row"]
        orders[order_id] = {
            "order_id": order_id,
            "status": statuses[source_row % len(statuses)],
            "estimated_delivery": delivery_windows[
                source_row % len(delivery_windows)
            ],
            "can_cancel": "false" if source_row % 2 else "true",
        }
    return orders


def parse_response(
    response_model: type[BaseModel], content: str
) -> tuple[dict[str, Any] | None, str | None]:
    try:
        parsed = response_model.model_validate_json(content)
    except ValidationError as error:
        return None, str(error).splitlines()[0]
    return parsed.model_dump(mode="json"), None


def evaluate_setup(
    client: Client,
    model: str,
    test_rows: list[dict[str, Any]],
    system: str,
    response_model: type[BaseModel],
    format_spec: str | dict[str, Any] | None,
    demonstrations: list[dict[str, str]] | None = None,
    setup_name: str = "",
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    records: list[dict[str, Any]] = []
    for row in test_rows:
        messages: list[Any] = [{"role": "system", "content": system}]
        if demonstrations:
            messages.extend(demonstrations)
        messages.append({"role": "user", "content": row["instruction"]})
        response = chat(client, model, messages, format_spec=format_spec)
        parsed, parse_error = parse_response(
            response_model, response.message.content or ""
        )
        predicted_intent = parsed["intent"] if parsed else None
        records.append(
            {
                "setup": setup_name,
                "source_row": row["source_row"],
                "expected_intent": row["intent"],
                "predicted_intent": predicted_intent,
                "expected_order_number": row["order_number"],
                "predicted_order_number": parsed["order_number"] if parsed else None,
                "parsed": parsed is not None,
                "parse_error": parse_error,
                "prompt_eval_count": response.prompt_eval_count,
                "response": response.message.content,
            }
        )
    parsed_count = sum(record["parsed"] for record in records)
    correct_count = sum(
        record["predicted_intent"] == record["expected_intent"] for record in records
    )
    order_rows = [row for row in test_rows if row["order_number"] is not None]
    order_records = [
        record for record in records if record["expected_order_number"] is not None
    ]
    summary = {
        "setup": setup_name,
        "test_count": len(records),
        "parsed_count": parsed_count,
        "parse_rate": parsed_count / len(records),
        "intent_correct": correct_count,
        "intent_accuracy": correct_count / len(records),
        "intent_accuracy_when_parsed": (
            correct_count / parsed_count if parsed_count else 0
        ),
        "mean_prompt_tokens": statistics.mean(
            record["prompt_eval_count"] for record in records
        ),
        "order_number_count": len(order_rows),
        "order_number_correct": sum(
            record["predicted_order_number"] == record["expected_order_number"]
            for record in order_records
        ),
        "order_number_accuracy": (
            sum(
                record["predicted_order_number"] == record["expected_order_number"]
                for record in order_records
            )
            / len(order_records)
            if order_records
            else None
        ),
        "order_number_field_correct": sum(
            record["parsed"]
            and record["predicted_order_number"] == record["expected_order_number"]
            for record in records
        ),
        "order_number_field_accuracy": sum(
            record["parsed"]
            and record["predicted_order_number"] == record["expected_order_number"]
            for record in records
        )
        / len(records),
    }
    return summary, records


def evaluate_tools(
    client: Client,
    model: str,
    test_rows: list[dict[str, Any]],
    system: str,
    response_model: type[BaseModel],
    orders: dict[str, dict[str, str]],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    records: list[dict[str, Any]] = []
    for row in test_rows:
        messages: list[Any] = [
            {"role": "system", "content": system},
            {"role": "user", "content": row["instruction"]},
        ]
        response, tool_calls, prompt_tokens = run_tool_turn(
            client,
            model,
            messages,
            response_model.model_json_schema(),
            orders,
            row["instruction"],
        )
        parsed, parse_error = parse_response(
            response_model, response.message.content or ""
        )
        expected_lookup = (
            row["intent"] in ORDER_LOOKUP_INTENTS
            and row["order_number"] is not None
        )
        matching_call = any(
            call["name"] == "get_order"
            and call["order_id"] == row["order_number"]
            and call["result"].get("found") is True
            for call in tool_calls
        )
        records.append(
            {
                "source_row": row["source_row"],
                "intent": row["intent"],
                "expected_order_number": row["order_number"],
                "lookup_expected": expected_lookup,
                "correct_lookup": matching_call,
                "tool_calls": tool_calls,
                "parsed": parsed is not None,
                "parse_error": parse_error,
                "predicted_intent": parsed["intent"] if parsed else None,
                "prompt_eval_count": prompt_tokens,
                "response": response.message.content,
            }
        )
    eligible = [record for record in records if record["lookup_expected"]]
    correct = sum(record["correct_lookup"] for record in eligible)
    return (
        {
            "setup": "schema_with_order_tool",
            "test_count": len(records),
            "tool_eligible_questions": len(eligible),
            "correct_order_tool_calls": correct,
            "correct_order_tool_call_share": correct / len(eligible) if eligible else None,
            "unexpected_tool_calls": sum(
                bool(record["tool_calls"])
                for record in records
                if not record["lookup_expected"]
            ),
            "parse_rate": sum(record["parsed"] for record in records) / len(records),
            "intent_accuracy": sum(
                record["predicted_intent"] == record["intent"] for record in records
            )
            / len(records),
            "mean_prompt_tokens": statistics.mean(
                record["prompt_eval_count"] for record in records
            ),
        },
        records,
    )


def measure_prompt_parts(
    client: Client,
    model: str,
    sections: dict[str, str],
    schema: dict[str, Any],
    demonstrations: list[dict[str, str]],
    sample_user_message: str,
    tool_schema: dict[str, Any],
) -> dict[str, Any]:
    components = dict(sections)
    components["json_schema_format"] = json.dumps(schema, separators=(",", ":"))
    components["three_examples"] = json.dumps(
        demonstrations, ensure_ascii=False, separators=(",", ":")
    )
    components["representative_user_message"] = sample_user_message
    components["read_only_tool_definition"] = json.dumps(
        tool_schema, separators=(",", ":")
    )
    return {
        "model": model,
        "counting_method": (
            "Ollama /api/generate with raw=true and prompt_eval_count; "
            "components are tokenized separately, so their sum excludes chat-template "
            "overhead and may differ slightly from a concatenated prompt."
        ),
        "component_tokens": {
            name: count_raw_tokens(client, model, text)
            for name, text in components.items()
        },
    }


def recommend_prompt_trim(setups: list[dict[str, Any]]) -> dict[str, Any]:
    by_name = {item["setup"]: item for item in setups}
    schema = by_name["schema"]
    few_shots = [
        by_name["three_shot_order_a"],
        by_name["three_shot_order_b"],
    ]
    examples_full = {
        "parse_rate": statistics.mean(item["parse_rate"] for item in few_shots),
        "intent_accuracy": statistics.mean(
            item["intent_accuracy"] for item in few_shots
        ),
        "mean_prompt_tokens": statistics.mean(
            item["mean_prompt_tokens"] for item in few_shots
        ),
    }
    candidates = [
        {
            "component": "optional_tone_guidance",
            "full": schema,
            "trimmed": by_name["schema_without_tone"],
            "trimmed_prompt": "schema_without_tone",
        },
        {
            "component": "three_few_shot_examples",
            "full": examples_full,
            "trimmed": schema,
            "trimmed_prompt": "schema",
        },
    ]
    for candidate in candidates:
        full = candidate["full"]
        trimmed = candidate["trimmed"]
        candidate["tokens_saved"] = (
            full["mean_prompt_tokens"] - trimmed["mean_prompt_tokens"]
        )
        candidate["intent_accuracy_change"] = (
            trimmed["intent_accuracy"] - full["intent_accuracy"]
        )
        candidate["parse_rate_change"] = trimmed["parse_rate"] - full["parse_rate"]
        candidate["safe_to_remove"] = (
            candidate["intent_accuracy_change"] >= 0
            and candidate["parse_rate_change"] >= 0
        )

    safe_candidates = [
        candidate for candidate in candidates if candidate["safe_to_remove"]
    ]
    selected = (
        max(safe_candidates, key=lambda item: item["tokens_saved"])
        if safe_candidates
        else max(
            candidates,
            key=lambda item: (
                item["intent_accuracy_change"],
                item["tokens_saved"],
            ),
        )
    )
    return {
        "action": "remove" if selected["safe_to_remove"] else "keep",
        "component": selected["component"],
        "recommended_setup": selected["trimmed_prompt"],
        "tokens_saved_per_request": round(selected["tokens_saved"], 2),
        "intent_accuracy_change": selected["intent_accuracy_change"],
        "parse_rate_change": selected["parse_rate_change"],
        "candidates": [
            {
                key: value
                for key, value in candidate.items()
                if key not in {"full", "trimmed"}
            }
            for candidate in candidates
        ],
    }


def write_results_markdown(results: dict[str, Any]) -> None:
    lines = [
        "# Support desk pipeline results",
        "",
        f"Model: `{results['model']}` "
        f"({results['model_size_bytes']:,} bytes)  ",
        f"Model digest: `{results['model_digest']}`  ",
        f"Dataset revision: `{results['dataset_revision']}`  ",
        f"Test set: {results['test_count']} fixed held-out messages",
        "",
        "## Prompting and schema results",
        "",
        "| Setup | Parse rate | Exact intent accuracy | Order-field accuracy | Mean prompt tokens |",
        "|---|---:|---:|---:|---:|",
    ]
    for item in results["prompt_setups"]:
        lines.append(
            f"| {item['setup']} | {item['parse_rate']:.1%} "
            f"| {item['intent_accuracy']:.1%} "
            f"| {item['order_number_field_accuracy']:.1%} "
            f"| {item['mean_prompt_tokens']:.1f} |"
        )
    tool = results["tool_evaluation"]
    tool_share = (
        f"{tool['correct_order_tool_calls']}/{tool['tool_eligible_questions']} "
        f"({tool['correct_order_tool_call_share']:.1%})"
        if tool["correct_order_tool_call_share"] is not None
        else "no eligible questions"
    )
    lines.extend(
        [
            "",
            "## Read-only order tool",
            "",
            f"Tool pipeline final response: {tool['parse_rate']:.1%} parse rate, "
            f"{tool['intent_accuracy']:.1%} exact intent accuracy, and "
            f"{tool['mean_prompt_tokens']:.1f} mean prompt tokens across its "
            "tool-decision and final-response calls.",
            f"Correct `get_order(order_id)` calls on eligible held-out order questions: "
            f"{tool_share}.",
            f"Unexpected tool calls on other questions: {tool['unexpected_tool_calls']}.",
            "",
            "## Prompt token breakdown",
            "",
            "| Prompt part | Standalone tokens |",
            "|---|---:|",
        ]
    )
    for name, count in results["token_breakdown"]["component_tokens"].items():
        lines.append(f"| {name} | {count} |")
    lines.extend(
        [
            "",
            f"Prompt trim: **{results['prompt_trim']['action']} "
            f"{results['prompt_trim']['component']}**. This changes exact intent "
            f"accuracy by {results['prompt_trim']['intent_accuracy_change']:+.1%}, "
            f"parse rate by {results['prompt_trim']['parse_rate_change']:+.1%}, "
            f"and saves {results['prompt_trim']['tokens_saved_per_request']:.1f} "
            "tokens per request. A component is removed only when neither measured "
            "metric declines.",
            "",
            "The report contains aggregate metrics only. Per-message outputs and the "
            "dataset split are local and excluded from Git.",
            "",
            "Mean prompt tokens are Ollama `prompt_eval_count` for the submitted chat "
            "messages, including chat-template overhead. The JSON schema and tool "
            "definition are passed as Ollama generation metadata, so their standalone "
            "token counts are listed separately and are not added to that mean.",
            "",
        ]
    )
    (ARTIFACTS_DIR / "results.md").write_text("\n".join(lines), encoding="utf-8")


def run(model: str) -> dict[str, Any]:
    if not (DATA_DIR / "manifest.json").exists():
        prepare_data()
    manifest = json.loads((DATA_DIR / "manifest.json").read_text(encoding="utf-8"))
    tuning = read_jsonl(DATA_DIR / "tune.jsonl")
    testing = read_jsonl(DATA_DIR / "test.jsonl")
    if len(tuning) != 50 or len(testing) != 50:
        raise ValueError("Expected the prepared 50-row tune/test split")

    intents = manifest["intents"]
    response_model = build_response_model(intents)
    schema = response_model.model_json_schema()
    preferred = tuple(i for i in PREFERRED_EXAMPLE_INTENTS if i in intents)
    examples = select_examples(tuning, preferred)
    demonstrations = example_messages(examples)
    client = Client(host="http://127.0.0.1:11434")
    model_info = next(
        (item for item in client.list().models if item.model == model),
        None,
    )
    if model_info is None or model_info.digest is None:
        raise ValueError(f"Model {model!r} is not available in the local Ollama store")
    base_sections = prompt_sections(intents)
    prompt_setups: list[dict[str, Any]] = []
    local_records: list[dict[str, Any]] = []

    configurations = [
        ("json_words", None, None, base_sections),
        ("json_mode", "json", None, base_sections),
        ("schema", schema, None, base_sections),
        ("three_shot_order_a", schema, demonstrations, base_sections),
        (
            "three_shot_order_b",
            schema,
            reverse_example_order(demonstrations),
            base_sections,
        ),
        ("schema_without_tone", schema, None, prompt_sections(intents, False)),
    ]
    for name, format_spec, example_turns, sections in configurations:
        setup_system = system_prompt(sections)
        summary, records = evaluate_setup(
            client,
            model,
            testing,
            setup_system,
            response_model,
            format_spec,
            example_turns,
            name,
        )
        prompt_setups.append(summary)
        local_records.extend(records)
        print(
            f"{name}: parse={summary['parse_rate']:.1%}, "
            f"intent={summary['intent_accuracy']:.1%}, "
            f"tokens={summary['mean_prompt_tokens']:.1f}"
        )

    prompt_trim = recommend_prompt_trim(prompt_setups)
    tool_sections = prompt_sections(
        intents,
        include_tone=not (
            prompt_trim["action"] == "remove"
            and prompt_trim["component"] == "optional_tone_guidance"
        ),
        include_tool_instruction=True,
    )
    orders = make_orders(testing)
    tool_summary, tool_records = evaluate_tools(
        client, model, testing, system_prompt(tool_sections), response_model, orders
    )
    local_records.extend(
        {"setup": "schema_with_order_tool", **record} for record in tool_records
    )
    print(
        "schema_with_order_tool: "
        f"correct calls={tool_summary['correct_order_tool_calls']}/"
        f"{tool_summary['tool_eligible_questions']}, "
        f"parse={tool_summary['parse_rate']:.1%}"
    )

    token_breakdown = measure_prompt_parts(
        client,
        model,
        tool_sections,
        schema,
        demonstrations,
        testing[0]["instruction"],
        GET_ORDER_TOOL,
    )
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    (DATA_DIR / "evaluation_records.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in local_records),
        encoding="utf-8",
    )
    results = {
        "model": model,
        "model_digest": model_info.digest,
        "model_size_bytes": model_info.size,
        "dataset_revision": manifest["revision"],
        "dataset_sha256": manifest["source_sha256"],
        "sample_seed": manifest["seed"],
        "tune_intent_counts": manifest["tune_intent_counts"],
        "test_intent_counts": manifest["test_intent_counts"],
        "test_order_number_count": manifest["test_order_numbers"],
        "test_count": len(testing),
        "tune_count": len(tuning),
        "intent_count": manifest["intent_count"],
        "model_options": OPTIONS,
        "prompt_setups": prompt_setups,
        "prompt_trim": prompt_trim,
        "tool_evaluation": tool_summary,
        "token_breakdown": token_breakdown,
    }
    (ARTIFACTS_DIR / "results.json").write_text(
        json.dumps(results, indent=2) + "\n", encoding="utf-8"
    )
    write_results_markdown(results)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the local support pipeline eval")
    parser.add_argument("--model", default=MODEL_DEFAULT)
    args = parser.parse_args()
    print(json.dumps(run(args.model), indent=2))


if __name__ == "__main__":
    main()
