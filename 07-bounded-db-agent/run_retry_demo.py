from __future__ import annotations

import json
import shutil
import sqlite3
import time
from pathlib import Path
from typing import Any

from database_agent import DatabaseTools

PROJECT_DIR = Path(__file__).parent
SOURCE_DB = PROJECT_DIR / "data" / "Chinook_Sqlite.sqlite"
DEMO_DB = PROJECT_DIR / "data" / "Chinook_RetryDemo.sqlite"
TRACE_PATH = PROJECT_DIR / "artifacts" / "retry_test.jsonl"
PLAYLIST_NAME = "Idempotency Retry Demonstration"
IDEMPOTENCY_KEY = "capstone-07-forced-timeout-demo-v1"


def _trace(
    attempt: int,
    arguments: dict[str, str],
    result: dict[str, Any],
    elapsed_ms: float,
    event: str,
) -> str:
    return (
        json.dumps(
            {
                "run_id": "idempotency-retry-demo",
                "step": attempt,
                "messages": [],
                "tool_call": {
                    "name": "create_playlist",
                    "arguments": arguments,
                },
                "tool_result": result,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "elapsed_ms": round(elapsed_ms, 3),
                "event": event,
            },
            ensure_ascii=False,
        )
        + "\n"
    )


def run_demo() -> dict[str, Any]:
    if not SOURCE_DB.exists():
        raise FileNotFoundError("Run prepare_data.py before the retry demonstration.")
    DEMO_DB.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(SOURCE_DB, DEMO_DB)
    tools = DatabaseTools(DEMO_DB)
    arguments = {
        "name": PLAYLIST_NAME,
        "idempotency_key": IDEMPOTENCY_KEY,
    }
    TRACE_PATH.parent.mkdir(parents=True, exist_ok=True)

    def forced_timeout() -> None:
        raise TimeoutError("forced timeout after database commit")

    with TRACE_PATH.open("w", encoding="utf-8") as trace:
        first_started = time.perf_counter()
        try:
            tools.create_playlist(**arguments, after_commit=forced_timeout)
        except TimeoutError as error:
            first_result = {
                "ok": False,
                "error": str(error),
                "commit_status": "committed; acknowledgment lost",
            }
        else:
            raise AssertionError("The forced timeout callback did not run")
        first_elapsed = (time.perf_counter() - first_started) * 1000
        trace.write(
            _trace(1, arguments, first_result, first_elapsed, "forced_timeout")
        )
        trace.flush()

        second_started = time.perf_counter()
        retry_result = tools.create_playlist(**arguments)
        second_elapsed = (time.perf_counter() - second_started) * 1000
        if not retry_result["ok"] or not retry_result["idempotency_replayed"]:
            raise AssertionError(
                f"Retry did not replay the committed result: {retry_result}"
            )
        trace.write(
            _trace(2, arguments, retry_result, second_elapsed, "idempotent_retry")
        )
        trace.flush()

    with sqlite3.connect(DEMO_DB) as connection:
        count = connection.execute(
            "SELECT COUNT(*) FROM Playlist WHERE Name=?", (PLAYLIST_NAME,)
        ).fetchone()[0]
    if count != 1:
        raise AssertionError(f"Expected exactly one playlist row, found {count}")
    return {
        "attempts": 2,
        "forced_timeout_after_commit": True,
        "retry_result": retry_result,
        "playlist_rows_with_demo_name": count,
        "trace_path": str(TRACE_PATH.relative_to(PROJECT_DIR)),
    }


if __name__ == "__main__":
    print(json.dumps(run_demo(), indent=2, ensure_ascii=False))
