from __future__ import annotations

import json
import sqlite3
import time
import urllib.error
import urllib.request
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

MAX_AGENT_STEPS = 10
MAX_SQL_ROWS = 40
MAX_SQL_RESULT_CHARS = 12_000
HIDDEN_TABLES = {"agentidempotencykeys"}
WRITE_ACTIONS = {
    sqlite3.SQLITE_INSERT,
    sqlite3.SQLITE_UPDATE,
    sqlite3.SQLITE_DELETE,
    sqlite3.SQLITE_CREATE_INDEX,
    sqlite3.SQLITE_CREATE_TABLE,
    sqlite3.SQLITE_CREATE_TEMP_INDEX,
    sqlite3.SQLITE_CREATE_TEMP_TABLE,
    sqlite3.SQLITE_CREATE_TEMP_TRIGGER,
    sqlite3.SQLITE_CREATE_TEMP_VIEW,
    sqlite3.SQLITE_CREATE_TRIGGER,
    sqlite3.SQLITE_CREATE_VIEW,
    sqlite3.SQLITE_DROP_INDEX,
    sqlite3.SQLITE_DROP_TABLE,
    sqlite3.SQLITE_DROP_TEMP_INDEX,
    sqlite3.SQLITE_DROP_TEMP_TABLE,
    sqlite3.SQLITE_DROP_TEMP_TRIGGER,
    sqlite3.SQLITE_DROP_TEMP_VIEW,
    sqlite3.SQLITE_DROP_TRIGGER,
    sqlite3.SQLITE_DROP_VIEW,
    sqlite3.SQLITE_ALTER_TABLE,
    sqlite3.SQLITE_ATTACH,
    sqlite3.SQLITE_DETACH,
    sqlite3.SQLITE_PRAGMA,
    sqlite3.SQLITE_TRANSACTION,
    sqlite3.SQLITE_SAVEPOINT,
}

BASELINE_PROMPT = """You answer questions about the Chinook music store database.
Use list_tables and describe_table to inspect the schema, then use run_sql to
query it. Only use read-only SQL. If a query errors, use the returned error to
correct it. Do not guess results. Finish only by calling final_answer with a
concise answer and answer_value containing only the canonical value requested.
Use one tool call per turn. Never exceed the configured limits."""

BASELINE_NO_TOOL_REMINDER = (
    "No tool was called. Use a tool and finish with final_answer."
)
FIXED_NO_TOOL_REMINDER = (
    "No tool was called. Use a tool and finish with final_answer. If a prior "
    "successful run_sql result contains the answer, copy its scalar into "
    "answer_value instead of repeating the query."
)

FIXED_PROMPT = """You answer questions about the Chinook music store database.
Use list_tables and describe_table to inspect the schema, then use run_sql to
query it. Only use read-only SQL. If a query errors, use the returned error to
correct it. Do not guess results.

You MUST finish by calling the final_answer function; plain text is never a
completed answer. After a successful run_sql result contains the requested
value, immediately call final_answer and copy that scalar exactly into
answer_value. Do not repeat a successful query or restate its result as prose.
Example: rows=[{"COUNT(*)":275}] means call final_answer with
{"answer":"There are 275 artists.","answer_value":"275"}.
Use one tool call per turn. Never exceed the configured limits."""

TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "list_tables",
            "description": "List user tables in the Chinook SQLite database.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "describe_table",
            "description": "Return columns, primary keys, and foreign keys for one table.",
            "parameters": {
                "type": "object",
                "properties": {"table_name": {"type": "string"}},
                "required": ["table_name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_sql",
            "description": "Execute one read-only SQLite query; errors are returned for repair.",
            "parameters": {
                "type": "object",
                "properties": {"sql": {"type": "string"}},
                "required": ["sql"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_playlist",
            "description": (
                "Create a playlist for an explicit user request. Repeating the "
                "same request with its idempotency key does not create duplicates."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "idempotency_key": {"type": "string"},
                },
                "required": ["name", "idempotency_key"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "final_answer",
            "description": "Finish the run with the answer and its canonical value.",
            "parameters": {
                "type": "object",
                "properties": {
                    "answer": {"type": "string"},
                    "answer_value": {"type": "string"},
                },
                "required": ["answer", "answer_value"],
            },
        },
    },
]


class OllamaError(RuntimeError):
    pass


class ChatClient(Protocol):
    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        *,
        num_predict: int,
        num_ctx: int,
    ) -> dict[str, Any]: ...


@dataclass(frozen=True)
class AgentConfig:
    model: str = "qwen2.5:7b"
    base_url: str = "http://127.0.0.1:11434"
    step_limit: int = MAX_AGENT_STEPS
    generated_token_budget: int = 1024
    per_turn_output_tokens: int = 192
    context_length: int = 8192
    request_timeout_seconds: int = 180

    def __post_init__(self) -> None:
        if not 1 <= self.step_limit <= MAX_AGENT_STEPS:
            raise ValueError(f"step_limit must be between 1 and {MAX_AGENT_STEPS}")
        if self.generated_token_budget < 1:
            raise ValueError("generated_token_budget must be positive")
        if self.per_turn_output_tokens < 1 or self.context_length < 1:
            raise ValueError("token limits must be positive")


@dataclass
class AgentResult:
    status: str
    answer: str | None
    answer_value: str | None
    steps: int
    prompt_tokens: int
    completion_tokens: int
    elapsed_ms: float
    error: str | None = None

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


class OllamaChatClient:
    def __init__(self, config: AgentConfig) -> None:
        self.config = config

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        *,
        num_predict: int,
        num_ctx: int,
    ) -> dict[str, Any]:
        payload = {
            "model": self.config.model,
            "messages": messages,
            "tools": tools,
            "stream": False,
            "options": {
                "temperature": 0,
                "num_predict": num_predict,
                "num_ctx": num_ctx,
            },
        }
        request = urllib.request.Request(
            self.config.base_url.rstrip("/") + "/api/chat",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(
                request, timeout=self.config.request_timeout_seconds
            ) as response:
                body = response.read()
        except urllib.error.HTTPError as error:
            detail = error.read().decode("utf-8", errors="replace")
            raise OllamaError(f"Ollama returned HTTP {error.code}: {detail}") from error
        except (urllib.error.URLError, TimeoutError, OSError) as error:
            raise OllamaError(f"Ollama request failed: {error}") from error
        try:
            result = json.loads(body)
        except json.JSONDecodeError as error:
            raise OllamaError("Ollama returned invalid JSON") from error
        if not isinstance(result, dict) or not isinstance(result.get("message"), dict):
            raise OllamaError("Ollama response did not contain a message")
        return result


class DatabaseTools:
    def __init__(self, database_path: Path) -> None:
        self.database_path = database_path

    def _open_readonly(self) -> sqlite3.Connection:
        uri = f"{self.database_path.resolve().as_uri()}?mode=ro"
        connection = sqlite3.connect(uri, uri=True, timeout=3)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA query_only=ON")
        return connection

    def list_tables(self) -> dict[str, Any]:
        with closing(self._open_readonly()) as connection:
            rows = connection.execute(
                "SELECT name FROM sqlite_master "
                "WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
            ).fetchall()
        tables = [
            row["name"]
            for row in rows
            if row["name"].casefold() not in HIDDEN_TABLES
        ]
        return {"ok": True, "tables": tables}

    def describe_table(self, table_name: str) -> dict[str, Any]:
        if not isinstance(table_name, str) or not table_name.strip():
            return {"ok": False, "error": "table_name must be a non-empty string"}
        with closing(self._open_readonly()) as connection:
            actual = connection.execute(
                "SELECT name FROM sqlite_master "
                "WHERE type='table' AND name=? COLLATE NOCASE",
                (table_name.strip(),),
            ).fetchone()
            if actual is None or actual["name"].casefold() in HIDDEN_TABLES:
                return {
                    "ok": False,
                    "error": f"Unknown table {table_name!r}; call list_tables first.",
                }
            quoted_name = actual["name"].replace('"', '""')
            columns = connection.execute(
                f'PRAGMA table_info("{quoted_name}")'
            ).fetchall()
            foreign_keys = connection.execute(
                f'PRAGMA foreign_key_list("{quoted_name}")'
            ).fetchall()
        return {
            "ok": True,
            "table": actual["name"],
            "columns": [
                {
                    "name": column["name"],
                    "type": column["type"],
                    "not_null": bool(column["notnull"]),
                    "primary_key_order": column["pk"],
                }
                for column in columns
            ],
            "foreign_keys": [
                {
                    "column": foreign_key["from"],
                    "references_table": foreign_key["table"],
                    "references_column": foreign_key["to"],
                }
                for foreign_key in foreign_keys
            ],
        }

    def run_sql(self, sql: str) -> dict[str, Any]:
        if not isinstance(sql, str) or not sql.strip():
            return {"ok": False, "error": "sql must be a non-empty string"}
        if len(sql) > 10_000:
            return {"ok": False, "error": "sql exceeds the 10000-character limit"}
        connection = self._open_readonly()

        def authorize(action: int, arg1: str | None, arg2: str | None, *_: Any) -> int:
            if action in WRITE_ACTIONS:
                return sqlite3.SQLITE_DENY
            if (
                action == sqlite3.SQLITE_READ
                and (arg1 or "").casefold() in HIDDEN_TABLES
            ):
                return sqlite3.SQLITE_DENY
            if action == sqlite3.SQLITE_FUNCTION and (arg2 or "").casefold() in {
                "load_extension",
                "readfile",
                "writefile",
            }:
                return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_OK

        connection.set_authorizer(authorize)
        connection.set_progress_handler(lambda: 1, 2_000)
        try:
            cursor = connection.execute(sql.strip())
            columns = [description[0] for description in (cursor.description or [])]
            rows = cursor.fetchmany(MAX_SQL_ROWS + 1)
            truncated = len(rows) > MAX_SQL_ROWS
            rows = rows[:MAX_SQL_ROWS]
            output_rows = [
                {
                    column: _json_value(value)
                    for column, value in zip(columns, row, strict=True)
                }
                for row in rows
            ]
            result: dict[str, Any] = {
                "ok": True,
                "columns": columns,
                "rows": output_rows,
                "truncated": truncated,
            }
            while output_rows and len(json.dumps(result, ensure_ascii=False)) > (
                MAX_SQL_RESULT_CHARS
            ):
                output_rows.pop()
                result["truncated"] = True
            return result
        except sqlite3.Error as error:
            return {"ok": False, "error": str(error)}
        finally:
            connection.close()

    def create_playlist(
        self,
        name: str,
        idempotency_key: str,
        *,
        after_commit: Any = None,
    ) -> dict[str, Any]:
        if not isinstance(name, str) or not name.strip() or len(name) > 120:
            return {
                "ok": False,
                "error": "name must contain 1 to 120 characters",
            }
        if (
            not isinstance(idempotency_key, str)
            or not idempotency_key.strip()
            or len(idempotency_key) > 128
        ):
            return {
                "ok": False,
                "error": "idempotency_key must contain 1 to 128 characters",
            }
        normalized_name = name.strip()
        request_hash = _stable_hash(normalized_name)
        connection = sqlite3.connect(self.database_path, timeout=5)
        try:
            connection.execute("PRAGMA foreign_keys=ON")
            connection.execute("BEGIN IMMEDIATE")
            connection.execute(
                "CREATE TABLE IF NOT EXISTS AgentIdempotencyKeys ("
                "IdempotencyKey TEXT PRIMARY KEY, RequestHash TEXT NOT NULL, "
                "PlaylistId INTEGER NOT NULL REFERENCES Playlist(PlaylistId))"
            )
            previous = connection.execute(
                "SELECT RequestHash, PlaylistId FROM AgentIdempotencyKeys "
                "WHERE IdempotencyKey=?",
                (idempotency_key,),
            ).fetchone()
            if previous is not None:
                connection.rollback()
                if previous[0] != request_hash:
                    return {
                        "ok": False,
                        "error": (
                            "idempotency_key was already used with a different "
                            "playlist name"
                        ),
                    }
                result = {
                    "ok": True,
                    "playlist_id": previous[1],
                    "name": normalized_name,
                    "created": False,
                    "idempotency_replayed": True,
                }
            else:
                cursor = connection.execute(
                    "INSERT INTO Playlist(Name) VALUES (?)", (normalized_name,)
                )
                playlist_id = cursor.lastrowid
                connection.execute(
                    "INSERT INTO AgentIdempotencyKeys "
                    "(IdempotencyKey, RequestHash, PlaylistId) VALUES (?, ?, ?)",
                    (idempotency_key, request_hash, playlist_id),
                )
                connection.commit()
                result = {
                    "ok": True,
                    "playlist_id": playlist_id,
                    "name": normalized_name,
                    "created": True,
                    "idempotency_replayed": False,
                }
        except sqlite3.Error:
            connection.rollback()
            raise
        finally:
            connection.close()
        if after_commit is not None and result["created"]:
            after_commit()
        return result


def _json_value(value: Any) -> Any:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return value


def _stable_hash(value: str) -> str:
    import hashlib

    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def canonical_scalar(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, float):
        return f"{value:.2f}"
    return str(value).strip()


def canonical_answers_match(expected: str, actual: str) -> bool:
    from decimal import Decimal, InvalidOperation

    expected_text = " ".join(str(expected).split()).casefold()
    actual_text = " ".join(str(actual).split()).casefold()
    try:
        return Decimal(expected_text) == Decimal(actual_text)
    except InvalidOperation:
        return expected_text == actual_text


class DatabaseAgent:
    def __init__(
        self,
        tools: DatabaseTools,
        client: ChatClient,
        config: AgentConfig,
        system_prompt: str = BASELINE_PROMPT,
        no_tool_reminder: str = BASELINE_NO_TOOL_REMINDER,
    ) -> None:
        self.tools = tools
        self.client = client
        self.config = config
        self.system_prompt = system_prompt
        self.no_tool_reminder = no_tool_reminder

    def run(
        self,
        question: str,
        trace_path: Path,
        *,
        run_id: str,
        question_id: str,
    ) -> AgentResult:
        trace_path.parent.mkdir(parents=True, exist_ok=True)
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": question},
        ]
        started = time.perf_counter()
        prompt_tokens = 0
        completion_tokens = 0
        result: AgentResult | None = None

        with trace_path.open("w", encoding="utf-8") as trace:
            for step in range(1, self.config.step_limit + 1):
                remaining = self.config.generated_token_budget - completion_tokens
                if remaining <= 0:
                    result = self._result(
                        "token_budget_exceeded",
                        None,
                        None,
                        step - 1,
                        prompt_tokens,
                        completion_tokens,
                        started,
                        "Generated-token budget exhausted before final_answer.",
                    )
                    break
                request_messages = json.loads(
                    json.dumps(messages, ensure_ascii=False)
                )
                turn_token_limit = min(
                    self.config.per_turn_output_tokens, remaining
                )
                turn_started = time.perf_counter()
                try:
                    response = self.client.chat(
                        messages,
                        TOOL_DEFINITIONS,
                        num_predict=turn_token_limit,
                        num_ctx=self.config.context_length,
                    )
                except OllamaError as error:
                    elapsed_ms = (time.perf_counter() - turn_started) * 1000
                    trace.write(
                        json.dumps(
                            {
                                "run_id": run_id,
                                "question_id": question_id,
                                "step": step,
                                "messages": request_messages,
                                "tool_call": None,
                                "tool_result": {"ok": False, "error": str(error)},
                                "prompt_tokens": 0,
                                "completion_tokens": 0,
                                "elapsed_ms": round(elapsed_ms, 3),
                                "event": "transport_error",
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                    trace.flush()
                    result = self._result(
                        "transport_error",
                        None,
                        None,
                        step,
                        prompt_tokens,
                        completion_tokens,
                        started,
                        str(error),
                    )
                    break
                elapsed_ms = (time.perf_counter() - turn_started) * 1000
                prompt_count = _nonnegative_int(response.get("prompt_eval_count"))
                completion_count = _nonnegative_int(response.get("eval_count"))
                prompt_tokens += prompt_count
                completion_tokens += completion_count
                message = response["message"]
                calls = message.get("tool_calls") or []
                history_message = {
                    "role": "assistant",
                    "content": message.get("content", ""),
                }
                if calls:
                    history_message["tool_calls"] = calls
                messages.append(history_message)

                if completion_count > turn_token_limit:
                    tool_result = {
                        "ok": False,
                        "error": "Model output exceeded the configured token budget.",
                    }
                    trace.write(
                        _trace_line(
                            run_id,
                            question_id,
                            step,
                            request_messages,
                            message,
                            calls,
                            tool_result,
                            prompt_count,
                            completion_count,
                            elapsed_ms,
                            "token_budget_exceeded",
                        )
                    )
                    trace.flush()
                    result = self._result(
                        "token_budget_exceeded",
                        None,
                        None,
                        step,
                        prompt_tokens,
                        completion_tokens,
                        started,
                        tool_result["error"],
                    )
                    break

                if len(calls) > 1:
                    tool_result = {
                        "ok": False,
                        "error": "Only one tool call is allowed per agent step.",
                    }
                    for call in calls:
                        function = call.get("function", {})
                        call_id = call.get("id")
                        tool_message: dict[str, Any] = {
                            "role": "tool",
                            "tool_name": function.get("name", "unknown"),
                            "content": json.dumps(tool_result),
                        }
                        if call_id:
                            tool_message["tool_call_id"] = call_id
                        messages.append(tool_message)
                elif not calls:
                    tool_result = {
                        "ok": False,
                        "error": self.no_tool_reminder,
                    }
                    messages.append(
                        {
                            "role": "user",
                            "content": tool_result["error"],
                        }
                    )
                else:
                    call = calls[0]
                    function = call.get("function", {})
                    name = function.get("name", "")
                    arguments = function.get("arguments", {})
                    if not isinstance(arguments, dict):
                        tool_result = {
                            "ok": False,
                            "error": "Tool arguments must be a JSON object.",
                        }
                    elif name == "final_answer":
                        answer = arguments.get("answer")
                        answer_value = arguments.get("answer_value")
                        if isinstance(answer, str) and isinstance(
                            answer_value, str
                        ):
                            tool_result = {"ok": True, "status": "completed"}
                            trace.write(
                                _trace_line(
                                    run_id,
                                    question_id,
                                    step,
                                    request_messages,
                                    message,
                                    calls,
                                    tool_result,
                                    prompt_count,
                                    completion_count,
                                    elapsed_ms,
                                    "final_answer",
                                )
                            )
                            trace.flush()
                            result = self._result(
                                "completed",
                                answer,
                                answer_value,
                                step,
                                prompt_tokens,
                                completion_tokens,
                                started,
                            )
                            break
                        tool_result = {
                            "ok": False,
                            "error": (
                                "final_answer requires string fields answer "
                                "and answer_value."
                            ),
                        }
                    else:
                        tool_result = self._dispatch(name, arguments)
                    call_id = call.get("id")
                    tool_message = {
                        "role": "tool",
                        "tool_name": name or "unknown",
                        "content": json.dumps(tool_result, ensure_ascii=False),
                    }
                    if call_id:
                        tool_message["tool_call_id"] = call_id
                    messages.append(tool_message)

                trace.write(
                    _trace_line(
                        run_id,
                        question_id,
                        step,
                        request_messages,
                        message,
                        calls,
                        tool_result,
                        prompt_count,
                        completion_count,
                        elapsed_ms,
                        "tool_step",
                    )
                )
                trace.flush()
            if result is None:
                result = self._result(
                    "step_limit_exceeded",
                    None,
                    None,
                    self.config.step_limit,
                    prompt_tokens,
                    completion_tokens,
                    started,
                    f"No final_answer within {self.config.step_limit} steps.",
                )
        return result

    def _dispatch(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if name == "list_tables":
            return self.tools.list_tables()
        if name == "describe_table":
            return self.tools.describe_table(arguments.get("table_name"))
        if name == "run_sql":
            return self.tools.run_sql(arguments.get("sql"))
        if name == "create_playlist":
            try:
                return self.tools.create_playlist(
                    arguments.get("name"),
                    arguments.get("idempotency_key"),
                )
            except sqlite3.Error as error:
                return {"ok": False, "error": str(error)}
        return {"ok": False, "error": f"Unknown tool {name!r}."}

    @staticmethod
    def _result(
        status: str,
        answer: str | None,
        answer_value: str | None,
        steps: int,
        prompt_tokens: int,
        completion_tokens: int,
        started: float,
        error: str | None = None,
    ) -> AgentResult:
        return AgentResult(
            status=status,
            answer=answer,
            answer_value=answer_value,
            steps=steps,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            elapsed_ms=round((time.perf_counter() - started) * 1000, 3),
            error=error,
        )


def _trace_line(
    run_id: str,
    question_id: str,
    step: int,
    messages: list[dict[str, Any]],
    assistant_message: dict[str, Any],
    calls: list[dict[str, Any]],
    tool_result: dict[str, Any],
    prompt_tokens: int,
    completion_tokens: int,
    elapsed_ms: float,
    event: str,
) -> str:
    return (
        json.dumps(
            {
                "run_id": run_id,
                "question_id": question_id,
                "step": step,
                "messages": messages,
                "assistant_message": assistant_message,
                "tool_call": calls[0] if len(calls) == 1 else calls or None,
                "tool_result": tool_result,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "elapsed_ms": round(elapsed_ms, 3),
                "event": event,
            },
            ensure_ascii=False,
        )
        + "\n"
    )


def _nonnegative_int(value: Any) -> int:
    try:
        return max(0, int(value))
    except (TypeError, ValueError):
        return 0
