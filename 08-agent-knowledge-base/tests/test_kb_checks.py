from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from scripts.check_wiki import check_wiki
from scripts.evaluate_answers import evaluate
from scripts.ingest_source import ingest
from scripts.lock_raw_sources import build_manifest
from scripts.post_edit_hook import run_hook


def _page(kind: str, content: str) -> str:
    return (
        "---\n"
        f"type: {kind}\n"
        "created: 2026-12-08\n"
        "updated: 2026-12-08\n"
        "---\n\n"
        f"{content}\n"
    )


class KnowledgeBaseChecksTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        (self.root / "raw").mkdir()
        (self.root / "wiki" / "sources").mkdir(parents=True)
        (self.root / "wiki" / "concepts").mkdir(parents=True)
        raw_record = json.dumps({"source_id": "fixture"}).encode("utf-8")
        (self.root / "raw" / "fixture.json").write_bytes(raw_record)
        digest = hashlib.sha256(raw_record).hexdigest()
        (self.root / "raw_manifest.json").write_text(
            json.dumps({"files": {"fixture.json": digest}}), encoding="utf-8"
        )
        self.write_page(
            "index.md",
            "index",
            "# Index\n\n[Overview](overview.md)\n[Log](log.md)\n"
            "[Source](sources/fixture.md)\n[Concept](concepts/agent-loop.md)",
        )
        self.write_page("log.md", "log", "# Log\n\n[Overview](overview.md)")
        self.write_page(
            "overview.md",
            "overview",
            "# Overview\n\n[Index](index.md)\n[Log](log.md)",
        )
        self.write_page(
            "sources/fixture.md",
            "source",
            "# Fixture\n\n[Agent loop](../concepts/agent-loop.md)",
        )
        self.write_page(
            "concepts/agent-loop.md",
            "concept",
            "# Agent loop\n\n[Fixture](../sources/fixture.md)",
        )

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def write_page(self, relative: str, kind: str, content: str) -> Path:
        path = self.root / "wiki" / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(_page(kind, content), encoding="utf-8")
        return path

    def test_valid_index_links_frontmatter_and_source_hash_pass(self) -> None:
        report = check_wiki(strict=True, project_root=self.root)
        self.assertTrue(report.ok, report.errors)
        self.assertEqual(report.indexed_pages, 4)
        self.assertEqual(report.ingested_sources, 1)

    def test_broken_link_is_reported(self) -> None:
        source = self.root / "wiki" / "sources" / "fixture.md"
        source.write_text(
            source.read_text(encoding="utf-8") + "\n[Missing](../missing.md)\n",
            encoding="utf-8",
        )
        report = check_wiki(project_root=self.root)
        self.assertTrue(any("broken link" in error for error in report.errors))

    def test_missing_source_concept_backlink_is_reported(self) -> None:
        concept = self.root / "wiki" / "concepts" / "agent-loop.md"
        concept.write_text(_page("concept", "# Agent loop"), encoding="utf-8")
        report = check_wiki(project_root=self.root)
        self.assertTrue(any("missing backlink" in error for error in report.errors))

    def test_unindexed_page_is_reported(self) -> None:
        self.write_page("concepts/unlisted.md", "concept", "# Unlisted")
        report = check_wiki(project_root=self.root)
        self.assertTrue(any("pages missing from wiki/index.md" in error for error in report.errors))

    def test_orphan_page_is_reported_even_if_indexed(self) -> None:
        self.write_page("concepts/orphan.md", "concept", "# Orphan")
        index = self.root / "wiki" / "index.md"
        index.write_text(
            index.read_text(encoding="utf-8") + "\n[Orphan](concepts/orphan.md)\n",
            encoding="utf-8",
        )
        report = check_wiki(project_root=self.root)
        self.assertTrue(any("orphan pages" in error for error in report.errors))

    def test_frontmatter_and_raw_hash_changes_are_reported(self) -> None:
        page = self.root / "wiki" / "overview.md"
        page.write_text("# Missing frontmatter\n", encoding="utf-8")
        (self.root / "raw" / "fixture.json").write_text(
            '{"source_id":"fixture","changed":true}', encoding="utf-8"
        )
        report = check_wiki(project_root=self.root)
        self.assertTrue(any("frontmatter" in error for error in report.errors))
        self.assertTrue(any("immutable raw source changed" in error for error in report.errors))

    def test_raw_lock_adds_new_sources_but_rejects_rewriting_old_ones(self) -> None:
        original = json.loads(
            (self.root / "raw_manifest.json").read_text(encoding="utf-8")
        )["files"]["fixture.json"]
        second = json.dumps({"source_id": "second-fixture"})
        (self.root / "raw" / "second-fixture.json").write_text(
            second, encoding="utf-8"
        )
        manifest = build_manifest(self.root)
        self.assertEqual(manifest["files"]["fixture.json"], original)
        self.assertIn("second-fixture.json", manifest["files"])

        (self.root / "raw" / "fixture.json").write_text(
            '{"source_id":"fixture","changed":true}', encoding="utf-8"
        )
        with self.assertRaisesRegex(ValueError, "modified"):
            build_manifest(self.root)

    def test_post_edit_hook_returns_diagnostics_to_the_agent(self) -> None:
        event = {"tool_input": {"file_path": "wiki/overview.md"}}
        status, message = run_hook(event, self.root)
        self.assertEqual(status, 0)
        self.assertEqual(message, "")

        overview = self.root / "wiki" / "overview.md"
        overview.write_text(
            overview.read_text(encoding="utf-8") + "\n[Missing](missing.md)\n",
            encoding="utf-8",
        )
        status, message = run_hook(event, self.root)
        self.assertEqual(status, 2)
        self.assertIn("broken link", message)

    def test_evaluator_requires_real_citations_and_abstentions(self) -> None:
        questions_dir = self.root / "questions"
        artifacts_dir = self.root / "artifacts"
        questions_dir.mkdir()
        artifacts_dir.mkdir()
        questions = [
            {
                "id": f"q{index:02}",
                "answerable": index <= 12,
                "expected_pages": ["wiki/concepts/agent-loop.md"] if index <= 12 else [],
            }
            for index in range(1, 16)
        ]
        (questions_dir / "questions.json").write_text(
            json.dumps({"questions": questions}), encoding="utf-8"
        )
        answers = []
        reviews = []
        for question in questions:
            answerable = question["answerable"]
            answers.append(
                {
                    "id": question["id"],
                    "answer": (
                        "A supported answer."
                        if answerable
                        else "The knowledge base does not cover this."
                    ),
                    "coverage": "answered" if answerable else "not_covered",
                    "citations": (
                        ["wiki/concepts/agent-loop.md"] if answerable else []
                    ),
                }
            )
            reviews.append(
                {
                    "id": question["id"],
                    "supported": answerable,
                    "note": "Fixture review",
                }
            )
        answers_path = artifacts_dir / "answers_before.json"
        reviews_path = questions_dir / "reviews_before.json"
        answers_path.write_text(json.dumps({"answers": answers}), encoding="utf-8")
        reviews_path.write_text(json.dumps({"reviews": reviews}), encoding="utf-8")
        report = evaluate(
            "before",
            project_root=self.root,
            answers_path=answers_path,
            reviews_path=reviews_path,
        )
        self.assertTrue(report["passed"], report)
        answers[0]["citations"] = ["wiki/concepts/nonexistent.md"]
        answers_path.write_text(json.dumps({"answers": answers}), encoding="utf-8")
        report = evaluate(
            "before",
            project_root=self.root,
            answers_path=answers_path,
            reviews_path=reviews_path,
        )
        self.assertFalse(report["passed"])
        self.assertTrue(report["invalid_citations"])

    def test_ingestion_retains_conflicting_claims_and_rejects_reingest(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "raw").mkdir()
            (root / "wiki" / "sources").mkdir(parents=True)
            (root / "wiki" / "concepts").mkdir(parents=True)
            (root / "wiki" / "index.md").write_text(
                _page(
                    "index",
                    "# Index\n\n[Log](log.md)\n\n## Pages\n\n"
                    "<!-- GENERATED PAGES START -->\n"
                    "<!-- GENERATED PAGES END -->",
                ),
                encoding="utf-8",
            )
            (root / "wiki" / "log.md").write_text(
                _page("log", "# Log\n\n[Overview](overview.md)"),
                encoding="utf-8",
            )
            (root / "wiki" / "overview.md").write_text(
                _page(
                    "overview",
                    "# Overview\n\n[Index](index.md)\n[Log](log.md)",
                ),
                encoding="utf-8",
            )
            files = {}
            for source_id, claim_id, value, year in (
                ("fixture-a", "claim-a", 72, "2024"),
                ("fixture-b", "claim-b", 81, "2025"),
            ):
                record = {
                    "source_id": source_id,
                    "title": f"Fixture source {source_id}",
                    "authors": "Test fixture",
                    "publication_date": f"{year}-01-01",
                    "accessed_date": "2026-12-08",
                    "url": f"https://example.test/{source_id}",
                    "rights": "Synthetic test data",
                    "summary": "A test-only claim.",
                    "concepts": [{"slug": "evaluation", "title": "Evaluation"}],
                    "claims": [
                        {
                            "claim_id": claim_id,
                            "concept": "evaluation",
                            "statement": f"The measured value is {value} percent.",
                            "scope": "Same fixed synthetic sample.",
                            "metric_key": "fixture.success-rate.v1",
                            "value": value,
                            "unit": "percent",
                        }
                    ],
                }
                raw_bytes = json.dumps(record).encode("utf-8")
                (root / "raw" / f"{source_id}.json").write_bytes(raw_bytes)
                files[f"{source_id}.json"] = hashlib.sha256(raw_bytes).hexdigest()
            (root / "raw_manifest.json").write_text(
                json.dumps({"files": files}), encoding="utf-8"
            )

            ingest("fixture-a", project_root=root)
            ingest("fixture-b", project_root=root)

            concept = (root / "wiki" / "concepts" / "evaluation.md").read_text(
                encoding="utf-8"
            )
            self.assertIn("72 percent", concept)
            self.assertIn("81 percent", concept)
            self.assertIn("Conflict note", concept)
            self.assertIn("../sources/fixture-a.md", concept)
            self.assertIn("../sources/fixture-b.md", concept)
            self.assertEqual(
                (root / "wiki" / "log.md").read_text(encoding="utf-8").count("Ingested "),
                2,
            )
            report = check_wiki(strict=True, project_root=root)
            self.assertTrue(report.ok, report.errors)
            with self.assertRaisesRegex(ValueError, "already ingested"):
                ingest("fixture-b", project_root=root)


if __name__ == "__main__":
    unittest.main()
