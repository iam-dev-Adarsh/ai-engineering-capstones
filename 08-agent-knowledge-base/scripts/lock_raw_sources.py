from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def build_manifest(project_root: Path = PROJECT_ROOT) -> dict[str, dict[str, str]]:
    raw_root = project_root / "raw"
    manifest_path = project_root / "raw_manifest.json"
    raw_files = sorted(raw_root.glob("*.json")) if raw_root.is_dir() else []
    if not raw_files:
        raise ValueError("raw/ contains no JSON source captures")
    existing: dict[str, str] = {}
    if manifest_path.exists():
        try:
            data = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise ValueError(f"cannot read existing raw manifest: {error}") from error
        if not isinstance(data, dict) or not isinstance(data.get("files"), dict):
            raise ValueError("existing manifest must contain a files object")
        existing = data["files"]

    present_names = {path.name for path in raw_files}
    removed = sorted(set(existing) - present_names)
    if removed:
        raise ValueError(f"locked raw files may not be removed: {', '.join(removed)}")

    files: dict[str, str] = {}
    for path in raw_files:
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise ValueError(f"{path.name} is not valid JSON: {error}") from error
        if not isinstance(record, dict) or record.get("source_id") != path.stem:
            raise ValueError(f"{path.name} must be an object with matching source_id")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if path.name in existing and existing[path.name] != digest:
            raise ValueError(f"locked raw source was modified: {path.name}")
        files[path.name] = digest
    return {"algorithm": "sha256", "files": files}


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Lock new raw source captures without changing existing hashes."
    )
    parser.add_argument(
        "--write",
        action="store_true",
        help="write the updated manifest; otherwise print a preview",
    )
    args = parser.parse_args()
    try:
        manifest = build_manifest()
    except ValueError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    rendered = json.dumps(manifest, indent=2) + "\n"
    if args.write:
        (PROJECT_ROOT / "raw_manifest.json").write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
