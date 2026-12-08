from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from datetime import date
from pathlib import Path

if __package__:
    from .check_wiki import PROJECT_ROOT, check_wiki
else:
    from check_wiki import PROJECT_ROOT, check_wiki

INDEX_START = "<!-- GENERATED PAGES START -->"
INDEX_END = "<!-- GENERATED PAGES END -->"


def _read_record(source_id: str, project_root: Path) -> tuple[dict, str]:
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", source_id):
        raise ValueError("source IDs may contain lowercase letters, digits, and hyphens only")
    path = project_root / "raw" / f"{source_id}.json"
    if not path.is_file():
        raise ValueError(f"source capture not found: {path.relative_to(project_root)}")
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"source capture is invalid JSON: {error}") from error
    if not isinstance(record, dict):
        raise ValueError("source capture must be a JSON object")
    if record.get("source_id") != source_id:
        raise ValueError("source_id does not match the capture filename")
    try:
        date.fromisoformat(record["publication_date"])
        date.fromisoformat(record["accessed_date"])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("publication_date and accessed_date must be ISO dates") from error
    if not all(
        isinstance(record.get(field), str) and record[field].strip()
        for field in ("title", "url", "summary")
    ):
        raise ValueError("capture must include non-empty title, url, and summary strings")
    if not isinstance(record.get("claims"), list) or not record["claims"]:
        raise ValueError("capture must include title, url, and at least one claim")
    if not isinstance(record.get("concepts"), list) or not record["concepts"]:
        raise ValueError("capture must include at least one concept")
    if not all(isinstance(item, dict) for item in record["concepts"]):
        raise ValueError("each concept must be an object")
    if not all(isinstance(item, dict) for item in record["claims"]):
        raise ValueError("each claim must be an object")
    for concept in record["concepts"]:
        slug = concept.get("slug", "")
        if (
            not isinstance(slug, str)
            or not re.fullmatch(r"[a-z0-9][a-z0-9-]*", slug)
            or not isinstance(concept.get("title"), str)
            or not concept["title"].strip()
        ):
            raise ValueError("concepts need a safe slug and a non-empty title")
    concepts = {item["slug"] for item in record["concepts"]}
    if len(concepts) != len(record["concepts"]):
        raise ValueError("concept slugs must be unique within a source")
    claim_ids = [claim.get("claim_id") for claim in record["claims"]]
    if not all(isinstance(claim_id, str) for claim_id in claim_ids):
        raise ValueError("claim IDs must be strings")
    if len(set(claim_ids)) != len(claim_ids):
        raise ValueError("claim IDs must be unique within a source")
    for claim in record["claims"]:
        if (
            not isinstance(claim.get("concept"), str)
            or claim.get("concept") not in concepts
            or not isinstance(claim.get("claim_id"), str)
            or not re.fullmatch(r"[a-z0-9][a-z0-9-]*", claim.get("claim_id", ""))
        ):
            raise ValueError("each claim needs a safe unique claim_id and declared concept")
        if not isinstance(claim.get("statement"), str) or not claim["statement"].strip():
            raise ValueError(f"claim {claim.get('claim_id')} is missing its statement")
        if "\n" in claim["statement"]:
            raise ValueError(f"claim {claim['claim_id']} must be a single line")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest_path = project_root / "raw_manifest.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot read raw_manifest.json: {error}") from error
    if not isinstance(manifest, dict) or not isinstance(manifest.get("files"), dict):
        raise ValueError("raw_manifest.json must contain a files object")
    if manifest["files"].get(path.name) != digest:
        raise ValueError(f"raw capture hash mismatch: {path.name}")
    return record, digest


def _frontmatter(type_name: str, created: str, updated: str) -> str:
    return (
        "---\n"
        f"type: {type_name}\n"
        f"created: {created}\n"
        f"updated: {updated}\n"
        "---\n"
    )


def _title_from_page(path: Path) -> str:
    text = path.read_text(encoding="utf-8")
    match = re.search(r"(?m)^#\s+(.+?)\s*$", text)
    if not match:
        raise ValueError(f"wiki page has no H1 title: {path}")
    return match.group(1)


def _update_index(project_root: Path) -> None:
    index_path = project_root / "wiki" / "index.md"
    text = index_path.read_text(encoding="utf-8")
    if INDEX_START not in text or INDEX_END not in text:
        raise ValueError("wiki/index.md is missing its generated-pages markers")
    pages = sorted(
        path
        for path in (project_root / "wiki").rglob("*.md")
        if path.name not in {"index.md", "log.md"}
    )
    entries = []
    for path in pages:
        relative = path.relative_to(index_path.parent).as_posix()
        entries.append(f"- [{_title_from_page(path)}]({relative})")
    generated = "\n".join(entries)
    start = text.index(INDEX_START) + len(INDEX_START)
    end = text.index(INDEX_END)
    text = text[:start] + "\n" + generated + "\n" + text[end:]
    text = re.sub(
        r"(?m)^updated: \d{4}-\d{2}-\d{2}$",
        f"updated: {date.today().isoformat()}",
        text,
        count=1,
    )
    index_path.write_text(text, encoding="utf-8")


def _render_claim(
    claim: dict, record: dict, source_page: Path, *, conflict: bool = False
) -> str:
    details = [
        f"- **Claim:** {claim['statement']}",
        f"- **Source date:** {record['publication_date']}",
        f"- **Source:** [{record['title']}]({source_page.as_posix()}).",
    ]
    if claim.get("scope"):
        details.append(f"- **Scope:** {claim['scope']}")
    if claim.get("metric_key"):
        details.append(f"- **Metric key:** `{claim['metric_key']}`")
    if claim.get("value") is not None:
        details.append(f"- **Reported value:** {claim['value']} {claim.get('unit', '')}".rstrip())
    if conflict:
        details.append(
            "- **Conflict note:** This differs from an earlier value with the same "
            "metric key. Both dated source claims are retained; no consensus is inferred."
        )
    return f"\n### {claim['claim_id']}\n\n" + "\n".join(details) + "\n"


def _create_or_append_pages(
    record: dict, digest: str, project_root: Path
) -> list[str]:
    source_id = record["source_id"]
    sources_dir = project_root / "wiki" / "sources"
    concepts_dir = project_root / "wiki" / "concepts"
    sources_dir.mkdir(parents=True, exist_ok=True)
    concepts_dir.mkdir(parents=True, exist_ok=True)
    source_path = sources_dir / f"{source_id}.md"
    if source_path.exists():
        raise ValueError(f"source already ingested: {source_id}")

    concepts = {concept["slug"]: concept for concept in record["concepts"]}
    source_links = [
        f"- [{concepts[slug]['title']}](../concepts/{slug}.md)"
        for slug in sorted({claim["concept"] for claim in record["claims"]})
    ]
    claim_lines = []
    for claim in record["claims"]:
        slug = claim["concept"]
        claim_lines.append(
            f"- **{claim['claim_id']}** ({record['publication_date']}): "
            f"{claim['statement']} — [{concepts[slug]['title']}](../concepts/{slug}.md)."
        )
    source_text = (
        _frontmatter(
            "source", record["accessed_date"], record["accessed_date"]
        )
        + f"\n# {record['title']}\n\n"
        + "## Concepts discussed\n\n"
        + "\n".join(source_links)
        + "\n\n## Bibliographic record\n\n"
        + f"- **Authors/organization:** {record.get('authors', 'Not stated')}\n"
        + f"- **Source type:** {record.get('source_type', 'publication')}\n"
        + f"- **{record.get('date_label', 'Published/updated')}:** "
        + f"{record['publication_date']}\n"
        + f"- **Accessed:** {record['accessed_date']}\n"
        + f"- **Original source:** [{record['title']}]({record['url']})\n"
        + f"- **Reuse note:** {record.get('rights', 'See the original source for terms.')}\n"
        + f"- **Raw capture:** [immutable record](../../raw/{source_id}.json), "
        + f"SHA-256 `{digest}`.\n\n"
        + "## Paraphrased summary\n\n"
        + record["summary"].strip()
        + "\n\n## Claims added\n\n"
        + "\n".join(claim_lines)
        + "\n\n[Knowledge-base overview](../overview.md).\n"
    )
    source_path.write_text(source_text, encoding="utf-8")

    for slug, concept in concepts.items():
        concept_path = concepts_dir / f"{slug}.md"
        if concept_path.exists():
            content = concept_path.read_text(encoding="utf-8")
            if not content.startswith("---\n") or "type: concept\n" not in content:
                raise ValueError(f"existing concept page has invalid metadata: {slug}")
        else:
            content = (
                _frontmatter("concept", record["accessed_date"], record["accessed_date"])
                + f"\n# {concept['title']}\n\n"
                + "## Evidence ledger\n"
            )
        additions = []
        for claim in record["claims"]:
            if claim["concept"] == slug:
                key = claim.get("metric_key")
                prior_values = re.findall(
                    r"(?ms)^### .+?(?=^### |\Z)",
                    content,
                )
                conflict = False
                if key and claim.get("value") is not None:
                    prior_values_for_key = [
                        block
                        for block in prior_values
                        if f"**Metric key:** `{key}`" in block
                    ]
                    expected_value = (
                        f"{claim['value']} {claim.get('unit', '')}".rstrip()
                    )
                    for block in prior_values_for_key:
                        previous_value = re.search(
                            r"(?m)^\- \*\*Reported value:\*\* (.+)$",
                            block,
                        )
                        if previous_value and previous_value.group(1) != expected_value:
                            conflict = True
                            break
                additions.append(
                    _render_claim(
                        claim,
                        record,
                        Path(f"../sources/{source_id}.md"),
                        conflict=conflict,
                    )
                )
        if not additions:
            continue
        for claim in record["claims"]:
            if claim["concept"] == slug:
                marker = f"### {claim['claim_id']}\n"
                if marker in content:
                    raise ValueError(
                        f"duplicate claim {claim['claim_id']} on concept page {slug}"
                    )
        content = re.sub(
            r"(?m)^updated: \d{4}-\d{2}-\d{2}$",
            f"updated: {date.today().isoformat()}",
            content,
            count=1,
        )
        content = content.rstrip() + "\n" + "".join(additions)
        concept_path.write_text(content, encoding="utf-8")
    return sorted({claim["concept"] for claim in record["claims"]})


def _append_log(
    record: dict, concept_slugs: list[str], digest: str, project_root: Path
) -> None:
    log_path = project_root / "wiki" / "log.md"
    text = log_path.read_text(encoding="utf-8")
    source_id = record["source_id"]
    if f"sources/{source_id}.md" in text:
        raise ValueError(f"ingestion log already contains {source_id}")
    links = ", ".join(
        f"[{slug}](concepts/{slug}.md)" for slug in concept_slugs
    )
    line = (
        f"- {record['accessed_date']} — Ingested "
        f"[{record['title']}](sources/{source_id}.md); updated {links}; "
        f"raw SHA-256 `{digest}`.\n"
    )
    text = re.sub(
        r"(?m)^updated: \d{4}-\d{2}-\d{2}$",
        f"updated: {date.today().isoformat()}",
        text,
        count=1,
    )
    log_path.write_text(text.rstrip() + "\n\n" + line, encoding="utf-8")


def _commit_wiki(source_id: str, title: str, project_root: Path) -> None:
    repository = subprocess.run(
        ["git", "rev-parse", "--show-toplevel"],
        cwd=project_root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    project_relative = project_root.relative_to(Path(repository)).as_posix()
    subprocess.run(
        ["git", "add", "--", f"{project_relative}/wiki"],
        cwd=repository,
        check=True,
    )
    message = (
        f"kb: ingest {source_id}\n\n"
        "Co-authored-by: Copilot <223556219+Copilot@users.noreply.github.com>"
    )
    subprocess.run(
        ["git", "commit", "-m", message],
        cwd=repository,
        check=True,
    )
    print(f"Committed wiki ingestion: {title}")


def ingest(
    source_id: str,
    *,
    commit: bool = False,
    project_root: Path = PROJECT_ROOT,
) -> None:
    project_root = project_root.resolve()
    record, digest = _read_record(source_id, project_root)
    concept_slugs = _create_or_append_pages(record, digest, project_root)
    _update_index(project_root)
    _append_log(record, concept_slugs, digest, project_root)
    report = check_wiki(project_root=project_root)
    if not report.ok:
        raise ValueError("wiki check failed:\n" + "\n".join(report.errors))
    print(
        f"Ingested {source_id}: {len(record['claims'])} claims across "
        f"{len(concept_slugs)} concepts."
    )
    if commit:
        _commit_wiki(source_id, record["title"], project_root)


def main() -> int:
    parser = argparse.ArgumentParser(description="Ingest one immutable source capture.")
    parser.add_argument("--source-id", required=True)
    parser.add_argument("--commit", action="store_true")
    args = parser.parse_args()
    try:
        ingest(args.source_id, commit=args.commit)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
