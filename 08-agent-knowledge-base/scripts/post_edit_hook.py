from __future__ import annotations

import json
import sys
from pathlib import Path

if __package__:
    from .check_wiki import PROJECT_ROOT, check_wiki
else:
    from check_wiki import PROJECT_ROOT, check_wiki


def run_hook(event: object, project_root: Path = PROJECT_ROOT) -> tuple[int, str]:
    if not isinstance(event, dict):
        return 2, "Knowledge-base hook event must be a JSON object."
    tool_input = event.get("tool_input", {})
    if not isinstance(tool_input, dict):
        return 2, "Knowledge-base hook event has invalid tool_input."
    edited_path = tool_input.get("file_path", "<unknown file>")
    report = check_wiki(project_root=project_root)
    if report.ok:
        return 0, ""
    message = (
        f"Knowledge-base check failed after editing {Path(str(edited_path)).name}:\n"
        + "\n".join(f"- {error}" for error in report.errors)
    )
    return 2, message


def main() -> int:
    try:
        event = json.load(sys.stdin)
    except json.JSONDecodeError as error:
        print(f"Knowledge-base hook could not parse event JSON: {error}", file=sys.stderr)
        return 2
    status, message = run_hook(event)
    if message:
        print(message, file=sys.stderr)
    return status


if __name__ == "__main__":
    raise SystemExit(main())
