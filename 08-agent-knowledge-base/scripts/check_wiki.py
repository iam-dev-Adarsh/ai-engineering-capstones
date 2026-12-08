from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from urllib.parse import unquote, urlsplit

PROJECT_ROOT = Path(__file__).resolve().parents[1]
WIKI_ROOT = PROJECT_ROOT / "wiki"
RAW_ROOT = PROJECT_ROOT / "raw"
RAW_MANIFEST = PROJECT_ROOT / "raw_manifest.json"
REQUIRED_FRONTMATTER = {"type", "created", "updated"}
ALLOWED_TYPES = {"index", "log", "overview", "source", "concept"}
MARKDOWN_LINK = re.compile(r"(?<!!)\[[^\]]+\]\((<[^>]+>|[^)]+)\)")


@dataclass(frozen=True)
class CheckReport:
    errors: list[str]
    pages: int
    indexed_pages: int
    raw_sources: int
    ingested_sources: int

    @property
    def ok(self) -> bool:
        return not self.errors


def _frontmatter(path: Path) -> tuple[dict[str, str], str | None]:
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return {}, "missing opening YAML frontmatter delimiter"
    try:
        closing = lines.index("---", 1)
    except ValueError:
        return {}, "missing closing YAML frontmatter delimiter"
    values: dict[str, str] = {}
    for line_number, line in enumerate(lines[1:closing], start=2):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        if line != line.lstrip():
            return {}, f"frontmatter line {line_number} uses unsupported indentation"
        if ":" not in line:
            return {}, f"frontmatter line {line_number} is not a key/value pair"
        key, value = line.split(":", 1)
        key = key.strip()
        value = value.strip()
        if not key or not value:
            return {}, f"frontmatter line {line_number} has an empty key or value"
        if key not in REQUIRED_FRONTMATTER:
            return {}, f"unsupported frontmatter field {key!r}"
        if key in values:
            return {}, f"duplicate frontmatter key {key!r}"
        values[key] = value.strip("\"'")
    missing = REQUIRED_FRONTMATTER - values.keys()
    if missing:
        return {}, f"missing required frontmatter fields: {', '.join(sorted(missing))}"
    if values["type"] not in ALLOWED_TYPES:
        return {}, f"unsupported page type {values['type']!r}"
    for field in ("created", "updated"):
        try:
            date.fromisoformat(values[field])
        except ValueError:
            return {}, f"{field} must be an ISO YYYY-MM-DD date"
    return values, None


def _without_fenced_code(text: str) -> str:
    return re.sub(
        r"(?ms)^[ \t]*```.*?^[ \t]*```[ \t]*$|^[ \t]*~~~.*?^[ \t]*~~~[ \t]*$",
        "",
        text,
    )


def _internal_target(source: Path, raw_target: str) -> Path | None:
    target = raw_target.strip()
    if target.startswith("<") and target.endswith(">"):
        target = target[1:-1]
    parsed = urlsplit(target)
    if parsed.scheme or parsed.netloc or target.startswith("#"):
        return None
    if not parsed.path:
        return None
    return (source.parent / unquote(parsed.path)).resolve()


def _resolve_links(path: Path, project_root: Path) -> tuple[list[Path], list[str]]:
    text = _without_fenced_code(path.read_text(encoding="utf-8"))
    targets: list[Path] = []
    errors: list[str] = []
    for match in MARKDOWN_LINK.finditer(text):
        raw_target = match.group(1).strip()
        if " " in raw_target and not raw_target.startswith("<"):
            raw_target = raw_target.split()[0]
        target = _internal_target(path, raw_target)
        if target is None:
            continue
        if target != project_root and project_root not in target.parents:
            errors.append(f"{path.relative_to(project_root)}: link escapes project: {raw_target}")
            continue
        if not target.is_file():
            errors.append(f"{path.relative_to(project_root)}: broken link: {raw_target}")
            continue
        targets.append(target)
    return targets, errors


def _check_raw_manifest(errors: list[str], project_root: Path) -> int:
    raw_root = project_root / "raw"
    raw_manifest = project_root / "raw_manifest.json"
    raw_files = sorted(raw_root.glob("*.json")) if raw_root.exists() else []
    if not raw_manifest.is_file():
        errors.append("missing raw_manifest.json")
        return len(raw_files)
    try:
        manifest = json.loads(raw_manifest.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        errors.append(f"raw_manifest.json cannot be parsed: {error}")
        return len(raw_files)
    if not isinstance(manifest, dict) or not isinstance(manifest.get("files"), dict):
        errors.append("raw_manifest.json must contain a files object")
        return len(raw_files)
    expected = manifest["files"]
    actual_paths = {path.name for path in raw_files}
    if set(expected) != actual_paths:
        missing = sorted(set(expected) - actual_paths)
        untracked = sorted(actual_paths - set(expected))
        if missing:
            errors.append(f"raw source files missing from disk: {', '.join(missing)}")
        if untracked:
            errors.append(f"raw files missing from manifest: {', '.join(untracked)}")
    for path in raw_files:
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            errors.append(f"{path.relative_to(project_root)} cannot be parsed: {error}")
            continue
        if not isinstance(record, dict):
            errors.append(f"{path.relative_to(project_root)} must be a JSON object")
            continue
        if record.get("source_id") != path.stem:
            errors.append(
                f"{path.relative_to(project_root)} source_id must match its filename"
            )
        recorded_hash = expected.get(path.name)
        actual_hash = hashlib.sha256(path.read_bytes()).hexdigest()
        if recorded_hash != actual_hash:
            errors.append(f"immutable raw source changed: {path.name}")
    return len(raw_files)


def check_wiki(*, strict: bool = False, project_root: Path = PROJECT_ROOT) -> CheckReport:
    project_root = project_root.resolve()
    wiki_root = project_root / "wiki"
    raw_root = project_root / "raw"
    errors: list[str] = []
    if not wiki_root.is_dir():
        return CheckReport(["missing wiki/ directory"], 0, 0, 0, 0)

    pages = sorted(wiki_root.rglob("*.md"))
    if not pages:
        errors.append("wiki/ contains no Markdown pages")
    page_set = {path.resolve() for path in pages}
    graph: dict[Path, set[Path]] = {}
    for page in pages:
        relative = page.relative_to(project_root)
        metadata, frontmatter_error = _frontmatter(page)
        if frontmatter_error:
            errors.append(f"{relative}: {frontmatter_error}")
        else:
            expected_type = {
                "index.md": "index",
                "log.md": "log",
                "overview.md": "overview",
            }.get(page.name)
            if page.parent == wiki_root / "sources":
                expected_type = "source"
            elif page.parent == wiki_root / "concepts":
                expected_type = "concept"
            if expected_type and metadata["type"] != expected_type:
                errors.append(
                    f"{relative}: expected page type {expected_type!r}, "
                    f"found {metadata['type']!r}"
                )
        targets, link_errors = _resolve_links(page, project_root)
        graph[page.resolve()] = {
            target for target in targets if target in page_set
        }
        errors.extend(link_errors)

    source_pages = {
        page.resolve() for page in pages if page.parent == wiki_root / "sources"
    }
    concept_pages = {
        page.resolve() for page in pages if page.parent == wiki_root / "concepts"
    }
    for source_page in source_pages:
        linked_concepts = graph[source_page] & concept_pages
        if not linked_concepts:
            errors.append(
                f"{source_page.relative_to(project_root)}: source must link to a concept page"
            )
        for concept_page in linked_concepts:
            if source_page not in graph[concept_page]:
                errors.append(
                    f"{concept_page.relative_to(project_root)}: missing backlink to "
                    f"{source_page.relative_to(project_root)}"
                )
    for concept_page in concept_pages:
        for source_page in graph[concept_page] & source_pages:
            if concept_page not in graph[source_page]:
                errors.append(
                    f"{source_page.relative_to(project_root)}: missing backlink to "
                    f"{concept_page.relative_to(project_root)}"
                )

    index_path = wiki_root / "index.md"
    if not index_path.is_file():
        errors.append("wiki/index.md is missing")
        indexed: set[Path] = set()
    else:
        indexed = graph.get(index_path.resolve(), set())
    index_page = (wiki_root / "index.md").resolve()
    indexable_pages = page_set - {index_page}
    not_indexed = sorted(
        path.relative_to(project_root).as_posix()
        for path in indexable_pages - indexed
    )
    if not_indexed:
        errors.append(f"pages missing from wiki/index.md: {', '.join(not_indexed)}")

    inbound: dict[Path, set[Path]] = {page: set() for page in page_set}
    for source, targets in graph.items():
        if source == index_page:
            continue
        for target in targets:
            inbound[target].add(source)
    orphans = sorted(
        path.relative_to(project_root).as_posix()
        for path in page_set
        if not inbound[path]
    )
    if orphans:
        errors.append(f"orphan pages: {', '.join(orphans)}")

    raw_count = _check_raw_manifest(errors, project_root)
    source_pages = {
        path.stem for path in (wiki_root / "sources").glob("*.md")
    }
    ingested_count = len(source_pages)
    if strict:
        raw_ids = {path.stem for path in raw_root.glob("*.json")}
        missing_sources = sorted(raw_ids - source_pages)
        if missing_sources:
            errors.append(f"raw sources not ingested: {', '.join(missing_sources)}")
        unbacked_sources = sorted(source_pages - raw_ids)
        if unbacked_sources:
            errors.append(f"source pages without raw capture: {', '.join(unbacked_sources)}")

    return CheckReport(
        errors=errors,
        pages=len(pages),
        indexed_pages=len(indexed & indexable_pages),
        raw_sources=raw_count,
        ingested_sources=ingested_count,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Check the Markdown knowledge base.")
    parser.add_argument(
        "--strict",
        action="store_true",
        help="also require every raw source to have a source page",
    )
    parser.add_argument("--json", action="store_true", help="print a JSON report")
    args = parser.parse_args()
    report = check_wiki(strict=args.strict)
    result = {
        "ok": report.ok,
        "pages": report.pages,
        "indexed_pages": report.indexed_pages,
        "raw_sources": report.raw_sources,
        "ingested_sources": report.ingested_sources,
        "errors": report.errors,
    }
    if args.json:
        print(json.dumps(result, indent=2))
    elif report.ok:
        print(
            "OK: "
            f"{report.pages} pages, {report.indexed_pages} indexed content pages, "
            f"{report.ingested_sources}/{report.raw_sources} sources ingested."
        )
    else:
        print("\n".join(f"ERROR: {error}" for error in report.errors), file=sys.stderr)
    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
