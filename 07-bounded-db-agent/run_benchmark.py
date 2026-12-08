from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tempfile
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

from database_agent import (
    BASELINE_NO_TOOL_REMINDER,
    BASELINE_PROMPT,
    FIXED_NO_TOOL_REMINDER,
    FIXED_PROMPT,
    AgentConfig,
    DatabaseAgent,
    DatabaseTools,
    OllamaChatClient,
    canonical_answers_match,
)
from prepare_data import DATA_URL, EXPECTED_SHA256, sha256_file

PROJECT_DIR = Path(__file__).parent
DATABASE_PATH = PROJECT_DIR / "data" / "Chinook_Sqlite.sqlite"
QUESTIONS_PATH = PROJECT_DIR / "questions.json"
ARTIFACTS_DIR = PROJECT_DIR / "artifacts"
TRACES_DIR = PROJECT_DIR / "traces"
REPEATS = 5


def load_questions() -> list[dict[str, Any]]:
    questions = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))
    if len(questions) != 20:
        raise ValueError(f"Expected 20 questions, found {len(questions)}")
    if len({question["id"] for question in questions}) != 20:
        raise ValueError("Question IDs must be unique")
    if any("expected_answer" not in question for question in questions):
        raise ValueError("Run prepare_questions.py to generate verified gold answers")
    return questions


def get_model_digest(base_url: str, model_name: str) -> str:
    request = urllib.request.Request(base_url.rstrip("/") + "/api/tags")
    try:
        with urllib.request.urlopen(request, timeout=5) as response:
            data = json.loads(response.read())
    except (urllib.error.URLError, TimeoutError, OSError) as error:
        raise RuntimeError(
            f"Ollama is unavailable at {base_url}: {error}. Start Ollama and retry."
        ) from error
    for model in data.get("models", []):
        if model.get("name") == model_name or model.get("model") == model_name:
            return str(model["digest"])
    raise RuntimeError(
        f"Model {model_name!r} is not available. Run `ollama pull {model_name}`."
    )


def run_phase(
    phase: str,
    model: str,
    base_url: str,
    system_prompt: str = BASELINE_PROMPT,
    no_tool_reminder: str = BASELINE_NO_TOOL_REMINDER,
) -> list[dict[str, Any]]:
    if phase not in {"before", "after"}:
        raise ValueError("phase must be 'before' or 'after'")
    if phase == "after" and not (ARTIFACTS_DIR / "runs_before.jsonl").exists():
        raise FileNotFoundError("Run and review the before phase before the after phase.")
    if not DATABASE_PATH.exists():
        raise FileNotFoundError(
            f"Missing database at {DATABASE_PATH}; run prepare_data.py first."
        )
    actual_database_hash = sha256_file(DATABASE_PATH)
    if actual_database_hash != EXPECTED_SHA256:
        raise ValueError(
            "Chinook database checksum mismatch; run prepare_data.py to restore "
            "the pinned release."
        )

    digest = get_model_digest(base_url, model)
    questions = load_questions()
    config = AgentConfig(model=model, base_url=base_url)
    client = OllamaChatClient(config)
    run_path = ARTIFACTS_DIR / f"runs_{phase}.jsonl"
    prompt_hash = hashlib.sha256(system_prompt.encode("utf-8")).hexdigest()
    records: list[dict[str, Any]] = []
    seen_run_ids: set[str] = set()
    if run_path.exists():
        for line_number, line in enumerate(
            run_path.read_text(encoding="utf-8").splitlines(), start=1
        ):
            if not line.strip():
                continue
            record = json.loads(line)
            if (
                record["phase"] != phase
                or record["model"] != model
                or record["model_digest"] != digest
                or record["prompt_sha256"] != prompt_hash
            ):
                raise ValueError(
                    f"{run_path}:{line_number} was produced with different "
                    "model, phase, or prompt settings"
                )
            if record["run_id"] in seen_run_ids:
                raise ValueError(f"Duplicate run ID in {run_path}: {record['run_id']}")
            seen_run_ids.add(record["run_id"])
            records.append(record)
    run_path.parent.mkdir(parents=True, exist_ok=True)
    TRACES_DIR.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="chinook-agent-") as temp_dir:
        temp_root = Path(temp_dir)
        with run_path.open("a", encoding="utf-8") as output:
            for question in questions:
                for repetition in range(1, REPEATS + 1):
                    run_id = f"{phase}-{question['id']}-r{repetition}"
                    if run_id in seen_run_ids:
                        continue
                    isolated_db = temp_root / f"{run_id}.sqlite"
                    shutil.copyfile(DATABASE_PATH, isolated_db)
                    trace_path = (
                        TRACES_DIR / phase / f"{question['id']}-r{repetition}.jsonl"
                    )
                    agent = DatabaseAgent(
                        DatabaseTools(isolated_db),
                        client,
                        config,
                        system_prompt=system_prompt,
                        no_tool_reminder=no_tool_reminder,
                    )
                    result = agent.run(
                        question["question"],
                        trace_path,
                        run_id=run_id,
                        question_id=question["id"],
                    )
                    success = (
                        result.status == "completed"
                        and result.answer_value is not None
                        and canonical_answers_match(
                            question["expected_answer"], result.answer_value
                        )
                    )
                    record = {
                        "run_id": run_id,
                        "phase": phase,
                        "question_id": question["id"],
                        "model": model,
                        "model_digest": digest,
                        "prompt_sha256": prompt_hash,
                        "expected_answer": question["expected_answer"],
                        "status": result.status,
                        "success": success,
                        "answer": result.answer,
                        "answer_value": result.answer_value,
                        "steps": result.steps,
                        "prompt_tokens": result.prompt_tokens,
                        "completion_tokens": result.completion_tokens,
                        "total_tokens": result.total_tokens,
                        "elapsed_ms": result.elapsed_ms,
                        "error": result.error,
                        "trace_path": str(trace_path.relative_to(PROJECT_DIR)),
                    }
                    records.append(record)
                    seen_run_ids.add(run_id)
                    output.write(json.dumps(record, ensure_ascii=False) + "\n")
                    output.flush()
                prior_successes = sum(
                    bool(record["success"])
                    for record in records
                    if record["question_id"] == question["id"]
                )
                print(
                    f"{phase} {question['id']}: "
                    f"{prior_successes}/{REPEATS} correct"
                )
    expected_run_count = len(questions) * REPEATS
    if len(records) != expected_run_count:
        raise ValueError(
            f"Expected {expected_run_count} runs, found {len(records)}"
        )
    if any(record["steps"] > 10 for record in records):
        raise AssertionError("A run exceeded the ten-step limit")
    return records


def summarize_phase(records: list[dict[str, Any]]) -> dict[str, Any]:
    if not records:
        raise ValueError("Cannot summarize an empty run set")
    by_question: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        by_question.setdefault(record["question_id"], []).append(record)
    if any(len(runs) != REPEATS for runs in by_question.values()):
        raise ValueError(f"Each question must have exactly {REPEATS} runs")
    pass3 = sum(
        (sum(run["success"] for run in runs) / len(runs)) ** 3
        for runs in by_question.values()
    ) / len(by_question)
    failure_categories = Counter(
        _failure_category(record)
        for record in records
        if not record["success"]
    )
    return {
        "runs": len(records),
        "questions": len(by_question),
        "successes": sum(bool(record["success"]) for record in records),
        "run_success_rate": sum(bool(record["success"]) for record in records)
        / len(records),
        "pass3": pass3,
        "average_steps": sum(record["steps"] for record in records) / len(records),
        "average_tokens": sum(record["total_tokens"] for record in records)
        / len(records),
        "max_steps": max(record["steps"] for record in records),
        "runs_over_step_limit": sum(record["steps"] > 10 for record in records),
        "failure_categories": dict(failure_categories),
        "per_question": {
            question_id: {
                "successes": sum(bool(run["success"]) for run in runs),
                "runs": len(runs),
                "average_steps": sum(run["steps"] for run in runs) / len(runs),
                "average_tokens": sum(run["total_tokens"] for run in runs)
                / len(runs),
            }
            for question_id, runs in sorted(by_question.items())
        },
        "model_digest": records[0]["model_digest"],
        "model": records[0]["model"],
        "prompt_sha256": records[0]["prompt_sha256"],
    }


def _failure_category(record: dict[str, Any]) -> str:
    if record["status"] != "completed":
        if record["status"] == "step_limit_exceeded":
            trace_path = PROJECT_DIR / record["trace_path"]
            trace_records = [
                json.loads(line)
                for line in trace_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            if any(
                item.get("tool_result", {}).get("error", "").startswith(
                    "No tool was called."
                )
                for item in trace_records
            ):
                return "plain_text_instead_of_final_answer"
        return record["status"]
    trace_path = PROJECT_DIR / record["trace_path"]
    trace_records = [
        json.loads(line)
        for line in trace_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    tool_names = []
    sql_results = []
    saw_tool_error = False
    for trace_record in trace_records:
        call = trace_record.get("tool_call")
        calls = call if isinstance(call, list) else [call]
        for tool_call in calls:
            if not isinstance(tool_call, dict):
                continue
            function = tool_call.get("function", {})
            name = function.get("name")
            if name:
                tool_names.append(name)
            if name == "run_sql":
                result = trace_record.get("tool_result", {})
                if result.get("ok"):
                    sql_results.extend(
                        value
                        for row in result.get("rows", [])
                        for value in row.values()
                    )
                else:
                    saw_tool_error = True
        if (
            trace_record.get("tool_result", {}).get("ok") is False
            and trace_record.get("event") == "tool_step"
        ):
            saw_tool_error = True
    if saw_tool_error:
        return "tool_error"
    if "run_sql" not in tool_names:
        return "finalized_without_sql"
    if any(
        canonical_answers_match(record["expected_answer"], str(value))
        for value in sql_results
        if value is not None
    ):
        return "correct_sql_value_not_copied"
    return "incorrect_sql_result"


def write_report(before: list[dict[str, Any]], after: list[dict[str, Any]]) -> None:
    before_summary = summarize_phase(before)
    after_summary = summarize_phase(after)
    if before_summary["model_digest"] != after_summary["model_digest"]:
        raise ValueError("Before and after runs must use the same model digest")
    if before_summary["prompt_sha256"] == after_summary["prompt_sha256"]:
        raise ValueError("Before and after must use different prompt revisions")
    database_hash = sha256_file(DATABASE_PATH)
    if database_hash != EXPECTED_SHA256:
        raise ValueError("Cannot report results for an unverified Chinook database")
    results = {
        "dataset": {
            "source": DATA_URL,
            "database_sha256": database_hash,
            "questions_sha256": hashlib.sha256(
                QUESTIONS_PATH.read_bytes()
            ).hexdigest(),
        },
        "method": {
            "repeats_per_question": REPEATS,
            "step_limit": 10,
            "generated_token_budget": 1024,
            "pass3_definition": (
                "Mean across questions of (observed successes / 5) cubed."
            ),
            "success_rule": (
                "Completed with final_answer.answer_value matching the SQL gold "
                "value after numeric or case-insensitive text normalization."
            ),
            "fix": (
                "Baseline traces repeatedly showed plain assistant prose after "
                "a successful SQL result, followed by another SQL call. The fixed "
                "prompt requires an immediate final_answer tool call and "
                "demonstrates copying the scalar value; the loop's no-tool "
                "reminder reinforces it."
            ),
        },
        "before": before_summary,
        "after": after_summary,
    }
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    (ARTIFACTS_DIR / "results.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (ARTIFACTS_DIR / "results.md").write_text(
        _render_markdown(results), encoding="utf-8"
    )


def _render_markdown(results: dict[str, Any]) -> str:
    before = results["before"]
    after = results["after"]
    lines = [
        "# Bounded database agent results",
        "",
        f"Model: `{before['model']}`; both phases used digest "
        f"`{before['model_digest']}`.",
        f"Chinook SHA-256: `{results['dataset']['database_sha256']}`; "
        f"question-set SHA-256: `{results['dataset']['questions_sha256']}`.",
        "Each of the 20 SQL-verified questions was run five times per phase.",
        "",
        "| Phase | Correct runs | Per-run success | pass^3 | Avg. steps | Avg. total tokens |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for label, summary in (("Before fix", before), ("After fix", after)):
        lines.append(
            f"| {label} | {summary['successes']}/{summary['runs']} "
            f"| {summary['run_success_rate']:.1%} | {summary['pass3']:.1%} "
            f"| {summary['average_steps']:.2f} | {summary['average_tokens']:.1f} |"
        )
    lines.extend(
        [
            "",
            "The step ceiling is 10; maximum observed steps were "
            f"{max(before['max_steps'], after['max_steps'])}. Runs over the "
            f"ceiling: {before['runs_over_step_limit']} before and "
            f"{after['runs_over_step_limit']} after.",
            "",
            "pass^3 is the mean across questions of the observed per-question "
            "success rate cubed, estimating three consecutive successful runs.",
            "",
            "## Failures before the fix",
            "",
            f"Failure categories: `{json.dumps(before['failure_categories'], sort_keys=True)}`.",
            "",
            "## Root cause and fix",
            "",
            results["method"]["fix"],
            "",
            "## Per-question success and cost",
            "",
            "| Question | Before | After | Steps before/after | Tokens before/after |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for question_id in sorted(before["per_question"]):
        before_q = before["per_question"][question_id]
        after_q = after["per_question"][question_id]
        lines.append(
            f"| {question_id} | {before_q['successes']}/5 | "
            f"{after_q['successes']}/5 | {before_q['average_steps']:.1f} / "
            f"{after_q['average_steps']:.1f} | {before_q['average_tokens']:.1f} / "
            f"{after_q['average_tokens']:.1f} |"
        )
    lines.extend(
        [
            "",
            "## Reproducibility and limits",
            "",
            "Every model turn and tool interaction is stored as one JSONL record "
            "under the local `traces/` directory. Aggregate per-run records are "
            "in `runs_before.jsonl` and `runs_after.jsonl`. The SQL answer checker "
            "does not ask a model to judge correctness.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("before", "after"), required=True)
    parser.add_argument("--model", default="qwen2.5:7b")
    parser.add_argument("--base-url", default="http://127.0.0.1:11434")
    args = parser.parse_args()
    if args.phase == "before":
        prompt = BASELINE_PROMPT
        no_tool_reminder = BASELINE_NO_TOOL_REMINDER
    else:
        prompt = FIXED_PROMPT
        no_tool_reminder = FIXED_NO_TOOL_REMINDER
    records = run_phase(
        args.phase,
        args.model,
        args.base_url,
        prompt,
        no_tool_reminder,
    )
    print(json.dumps(summarize_phase(records), indent=2))
    if args.phase == "after":
        before_path = ARTIFACTS_DIR / "runs_before.jsonl"
        before = [
            json.loads(line)
            for line in before_path.read_text(encoding="utf-8").splitlines()
            if line
        ]
        write_report(before, records)


if __name__ == "__main__":
    main()
