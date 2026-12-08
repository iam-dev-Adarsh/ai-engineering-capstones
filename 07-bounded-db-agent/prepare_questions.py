from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

from database_agent import canonical_scalar

PROJECT_DIR = Path(__file__).parent
DATABASE_PATH = PROJECT_DIR / "data" / "Chinook_Sqlite.sqlite"
QUESTIONS_PATH = PROJECT_DIR / "questions.json"


def prepare_questions(
    database_path: Path = DATABASE_PATH,
    questions_path: Path = QUESTIONS_PATH,
) -> list[dict[str, Any]]:
    questions = json.loads(questions_path.read_text(encoding="utf-8"))
    uri = f"{database_path.resolve().as_uri()}?mode=ro"
    with sqlite3.connect(uri, uri=True) as connection:
        for question in questions:
            cursor = connection.execute(question["expected_sql"])
            columns = cursor.fetchall()
            if len(cursor.description or []) != 1 or len(columns) != 1:
                raise ValueError(
                    f"{question['id']} gold SQL must return exactly one value"
                )
            answer = canonical_scalar(columns[0][0])
            existing = question.get("expected_answer")
            if existing is not None and existing != answer:
                raise ValueError(
                    f"{question['id']} expected {existing!r}, SQL returned {answer!r}"
                )
            question["expected_answer"] = answer

    questions_path.write_text(
        json.dumps(questions, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return questions


if __name__ == "__main__":
    prepared = prepare_questions()
    print(f"Verified gold SQL for {len(prepared)} questions.")
    for question in prepared:
        print(f"{question['id']}: {question['expected_answer']}")
