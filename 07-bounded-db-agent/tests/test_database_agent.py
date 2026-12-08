from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest
import run_benchmark
from database_agent import (
    AgentConfig,
    DatabaseAgent,
    DatabaseTools,
    canonical_answers_match,
)


def create_database(path: Path) -> Path:
    with closing(sqlite3.connect(path)) as connection:
        connection.executescript(
            """
            CREATE TABLE Artist(ArtistId INTEGER PRIMARY KEY, Name TEXT NOT NULL);
            CREATE TABLE Playlist(
                PlaylistId INTEGER PRIMARY KEY AUTOINCREMENT,
                Name TEXT NOT NULL
            );
            INSERT INTO Artist(Name) VALUES ('Test Artist');
            """
        )
        connection.commit()
    return path


def tool_call(name: str, arguments: dict[str, Any], call_id: str = "call-1") -> dict:
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": arguments},
    }


def model_response(
    *,
    calls: list[dict] | None = None,
    content: str = "",
    prompt_tokens: int = 20,
    output_tokens: int = 5,
) -> dict:
    message: dict[str, Any] = {"role": "assistant", "content": content}
    if calls:
        message["tool_calls"] = calls
    return {
        "message": message,
        "prompt_eval_count": prompt_tokens,
        "eval_count": output_tokens,
    }


class ScriptedClient:
    def __init__(self, responses: list[dict]) -> None:
        self.responses = responses
        self.calls = 0
        self.message_snapshots: list[list[dict[str, Any]]] = []

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        *,
        num_predict: int,
        num_ctx: int,
    ) -> dict[str, Any]:
        self.calls += 1
        self.message_snapshots.append(json.loads(json.dumps(messages)))
        return self.responses.pop(0)


def test_read_only_sql_rejects_writes_and_returns_actionable_errors(tmp_path: Path):
    database = create_database(tmp_path / "chinook.sqlite")
    tools = DatabaseTools(database)

    assert tools.list_tables()["tables"] == ["Artist", "Playlist"]
    assert tools.run_sql("SELECT Name FROM Artist")["rows"] == [
        {"Name": "Test Artist"}
    ]
    invalid = tools.run_sql("SELECT MissingColumn FROM Artist")
    multiple = tools.run_sql("SELECT 1; SELECT 2")
    write = tools.run_sql("DELETE FROM Artist")

    assert invalid["ok"] is False
    assert "no such column" in invalid["error"].lower()
    assert multiple["ok"] is False
    assert write["ok"] is False
    assert tools.run_sql("SELECT COUNT(*) AS n FROM Artist")["rows"] == [{"n": 1}]


def test_describe_table_reports_columns_and_foreign_keys(tmp_path: Path):
    database = create_database(tmp_path / "chinook.sqlite")
    tools = DatabaseTools(database)
    result = tools.describe_table("Artist")
    assert result["ok"] is True
    assert result["columns"][0]["name"] == "ArtistId"
    assert tools.describe_table("Unknown")["ok"] is False
    database.unlink()
    assert not database.exists()


def test_playlist_retry_after_committed_timeout_is_idempotent(tmp_path: Path):
    database = create_database(tmp_path / "chinook.sqlite")
    tools = DatabaseTools(database)

    def timeout_after_commit() -> None:
        raise TimeoutError("acknowledgment lost")

    with pytest.raises(TimeoutError, match="acknowledgment lost"):
        tools.create_playlist(
            "Retry Once",
            "request-42",
            after_commit=timeout_after_commit,
        )
    retry = tools.create_playlist("Retry Once", "request-42")
    assert retry["idempotency_replayed"] is True
    assert tools.run_sql(
        "SELECT COUNT(*) AS n FROM Playlist WHERE Name='Retry Once'"
    )["rows"] == [{"n": 1}]
    assert tools.run_sql("SELECT * FROM AgentIdempotencyKeys")["ok"] is False

    conflict = tools.create_playlist("Different Name", "request-42")
    assert conflict["ok"] is False


def test_agent_finishes_only_with_final_answer_and_writes_jsonl_trace(
    tmp_path: Path,
):
    database = create_database(tmp_path / "chinook.sqlite")
    client = ScriptedClient(
        [
            model_response(content="The answer is 275."),
            model_response(
                calls=[
                    tool_call(
                        "final_answer",
                        {"answer": "There are 275 artists.", "answer_value": "275"},
                    )
                ]
            ),
        ]
    )
    agent = DatabaseAgent(
        DatabaseTools(database),
        client,
        AgentConfig(generated_token_budget=20),
    )

    result = agent.run(
        "Count artists",
        tmp_path / "traces" / "run.jsonl",
        run_id="run-1",
        question_id="q01",
    )

    assert result.status == "completed"
    assert result.steps == 2
    assert result.answer_value == "275"
    lines = (tmp_path / "traces" / "run.jsonl").read_text().splitlines()
    assert len(lines) == 2
    assert all("messages" in json.loads(line) for line in lines)
    assert json.loads(lines[-1])["event"] == "final_answer"


def test_sql_error_is_returned_to_the_model_for_repair(tmp_path: Path):
    database = create_database(tmp_path / "chinook.sqlite")
    client = ScriptedClient(
        [
            model_response(
                calls=[
                    tool_call(
                        "run_sql",
                        {"sql": "SELECT MissingColumn FROM Artist"},
                    )
                ]
            ),
            model_response(
                calls=[
                    tool_call(
                        "final_answer",
                        {"answer": "No matching value.", "answer_value": "0"},
                    )
                ]
            ),
        ]
    )
    agent = DatabaseAgent(
        DatabaseTools(database),
        client,
        AgentConfig(generated_token_budget=20),
    )

    result = agent.run(
        "Count artists",
        tmp_path / "sql-error.jsonl",
        run_id="sql-error",
        question_id="q01",
    )

    assert result.status == "completed"
    second_messages = client.message_snapshots[1]
    tool_reply = next(message for message in second_messages if message["role"] == "tool")
    assert "no such column" in tool_reply["content"].lower()


def test_agent_enforces_step_and_generated_token_limits(tmp_path: Path):
    database = create_database(tmp_path / "chinook.sqlite")
    call = model_response(
        calls=[tool_call("list_tables", {})],
        prompt_tokens=8,
        output_tokens=3,
    )
    step_client = ScriptedClient([call, call])
    step_agent = DatabaseAgent(
        DatabaseTools(database),
        step_client,
        AgentConfig(step_limit=2, generated_token_budget=20),
    )
    step_result = step_agent.run(
        "Find tables",
        tmp_path / "step-limit.jsonl",
        run_id="step-limit",
        question_id="q00",
    )
    assert step_result.status == "step_limit_exceeded"
    assert step_result.steps == 2
    assert step_client.calls == 2

    token_client = ScriptedClient([call])
    token_agent = DatabaseAgent(
        DatabaseTools(database),
        token_client,
        AgentConfig(step_limit=10, generated_token_budget=3),
    )
    token_result = token_agent.run(
        "Find tables",
        tmp_path / "token-limit.jsonl",
        run_id="token-limit",
        question_id="q00",
    )
    assert token_result.status == "token_budget_exceeded"
    assert token_result.steps == 1
    assert token_client.calls == 1


def test_agent_config_cannot_raise_the_ten_step_ceiling():
    with pytest.raises(ValueError, match="step_limit"):
        AgentConfig(step_limit=11)


def test_summary_computes_per_question_pass3_and_average_cost(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(run_benchmark, "PROJECT_DIR", tmp_path)
    (tmp_path / "failure.jsonl").write_text(
        json.dumps(
            {
                "tool_call": {
                    "function": {"name": "final_answer", "arguments": {}}
                },
                "tool_result": {"ok": True},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    records = [
        {
            "question_id": "q01",
            "success": index < 2,
            "status": "completed",
            "steps": index + 1,
            "total_tokens": 10 * (index + 1),
            "model_digest": "sha256:test",
            "model": "qwen2.5:7b",
            "prompt_sha256": "prompt",
            "trace_path": "failure.jsonl",
            "expected_answer": "275",
            "answer_value": "275" if index < 2 else "wrong",
        }
        for index in range(5)
    ]

    summary = run_benchmark.summarize_phase(records)

    assert summary["run_success_rate"] == pytest.approx(0.4)
    assert summary["pass3"] == pytest.approx(0.4**3)
    assert summary["average_steps"] == pytest.approx(3)
    assert summary["average_tokens"] == pytest.approx(30)


@pytest.mark.parametrize(
    ("expected", "actual", "matches"),
    [("275", "275.0", True), ("Jane Peacock", "jane peacock", True), ("5", "6", False)],
)
def test_canonical_answer_comparison(expected: str, actual: str, matches: bool):
    assert canonical_answers_match(expected, actual) is matches
