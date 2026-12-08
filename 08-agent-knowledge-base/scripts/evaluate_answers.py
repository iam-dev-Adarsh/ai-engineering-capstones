from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REFUSAL_PHRASE = re.compile(r"knowledge base does not cover", re.IGNORECASE)


def _load(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot read {path}: {error}") from error


def _citation_exists(citation: str, project_root: Path) -> bool:
    path = Path(citation)
    if path.is_absolute() or ".." in path.parts or path.suffix.lower() != ".md":
        return False
    target = (project_root / path).resolve()
    wiki_root = (project_root / "wiki").resolve()
    return target.is_file() and (target == wiki_root or wiki_root in target.parents)


def evaluate(
    phase: str,
    *,
    project_root: Path = PROJECT_ROOT,
    answers_path: Path | None = None,
    reviews_path: Path | None = None,
) -> dict:
    project_root = project_root.resolve()
    answers_path = answers_path or project_root / "artifacts" / f"answers_{phase}.json"
    reviews_path = reviews_path or project_root / "questions" / f"reviews_{phase}.json"
    question_data = _load(project_root / "questions" / "questions.json")
    answer_data = _load(answers_path)
    review_data = _load(reviews_path)
    questions = {item["id"]: item for item in question_data["questions"]}
    answers = {item["id"]: item for item in answer_data["answers"]}
    reviews = {item["id"]: item for item in review_data["reviews"]}
    errors: list[str] = []
    if len(questions) != 15:
        errors.append(f"expected 15 benchmark questions, found {len(questions)}")
    if len(questions) != len(question_data["questions"]):
        errors.append("question IDs must be unique")
    if len(answers) != len(answer_data["answers"]):
        errors.append("answer IDs must be unique")
    if len(reviews) != len(review_data["reviews"]):
        errors.append("review IDs must be unique")
    if set(answers) != set(questions):
        errors.append("answer IDs do not exactly match the question IDs")
    if set(reviews) != set(questions):
        errors.append("review IDs do not exactly match the question IDs")
    for question_id, review in reviews.items():
        if not isinstance(review.get("note"), str) or not review["note"].strip():
            errors.append(f"{question_id} is missing the human support-review note")

    invalid_citations: list[dict] = []
    for question in questions.values():
        for expected_page in question.get("expected_pages", []):
            if not _citation_exists(expected_page, project_root):
                errors.append(
                    f"{question['id']} expected page does not exist: {expected_page}"
                )
    for question_id, answer in answers.items():
        for citation in answer.get("citations", []):
            if not _citation_exists(citation, project_root):
                invalid_citations.append({"id": question_id, "citation": citation})
        question = questions.get(question_id)
        expected_coverage = (
            "answered" if question and question["answerable"] else "not_covered"
        )
        if answer.get("coverage") != expected_coverage:
            errors.append(
                f"{question_id} coverage must be {expected_coverage!r}"
            )

    answerable = [item for item in questions.values() if item["answerable"]]
    unanswerable = [item for item in questions.values() if not item["answerable"]]
    supported = 0
    for question in answerable:
        answer = answers.get(question["id"], {})
        review = reviews.get(question["id"], {})
        expected = set(question.get("expected_pages", []))
        cited = set(answer.get("citations", []))
        if (
            review.get("supported") is True
            and bool(review.get("note", "").strip())
            and expected.intersection(cited)
            and all(_citation_exists(path, project_root) for path in cited)
        ):
            supported += 1

    correct_abstentions = 0
    for question in unanswerable:
        answer = answers.get(question["id"], {})
        text = answer.get("answer", "")
        citations = answer.get("citations", [])
        if REFUSAL_PHRASE.search(text) and not citations:
            correct_abstentions += 1

    report = {
        "phase": phase,
        "questions": len(questions),
        "answerable": len(answerable),
        "supported_answerable": supported,
        "unanswerable": len(unanswerable),
        "correct_abstentions": correct_abstentions,
        "citations": sum(len(item.get("citations", [])) for item in answers.values()),
        "invalid_citations": invalid_citations,
        "errors": errors,
        "passed": (
            not errors
            and not invalid_citations
            and supported >= 10
            and correct_abstentions == len(unanswerable) == 3
        ),
    }
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate cited QA answers and review scores.")
    parser.add_argument("--phase", choices=("before", "after"), required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        report = evaluate(args.phase)
    except ValueError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    output = json.dumps(report, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output + "\n", encoding="utf-8")
    print(output)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
