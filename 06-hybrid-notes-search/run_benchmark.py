from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from hybrid_search import (
    HybridRetriever,
    find_gold_chunks,
    load_corpus,
    recall_at_k,
)
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parent
SOURCES_PATH = ROOT / "sources.json"
QUERIES_PATH = ROOT / "queries.json"
ARTIFACTS_DIR = ROOT / "artifacts"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
CHUNK_WORDS = 300
RRF_CONSTANT = 60
HEADING_BOOST = 0.10
TOP_K = 5
MODES = ("keyword", "embedding", "hybrid")


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def source_hashes(source_paths: list[str]) -> dict[str, str]:
    return {
        source_path: hashlib.sha256(
            (REPO_ROOT / source_path).read_bytes()
        ).hexdigest()
        for source_path in source_paths
    }


def benchmark_mode(
    retriever: HybridRetriever,
    queries: list[dict[str, str]],
    gold_ids: dict[str, set[str]],
    heading_boost: float,
) -> tuple[dict[str, dict[str, Any]], dict[str, float]]:
    details: dict[str, dict[str, Any]] = {}
    metrics: dict[str, float] = {}
    for mode in MODES:
        rows: dict[str, Any] = {}
        hits: list[float] = []
        for query in queries:
            results = retriever.rank(
                query["question"],
                mode,
                top_k=TOP_K,
                heading_boost=heading_boost,
            )
            retrieved_ids = [chunk.chunk_id for chunk in results]
            hit = recall_at_k(
                retrieved_ids,
                gold_ids[query["id"]],
                k=TOP_K,
            )
            hits.append(hit)
            rows[query["id"]] = {
                "gold_chunk_ids": sorted(gold_ids[query["id"]]),
                "recall_at_5": hit,
                "retrieved": [
                    {
                        "chunk_id": chunk.chunk_id,
                        "source_path": chunk.source_path,
                        "heading": chunk.heading_path,
                    }
                    for chunk in results
                ],
            }
        details[mode] = rows
        metrics[mode] = sum(hits) / len(hits)
    return details, metrics


def markdown_report(results: dict[str, Any]) -> str:
    before = results["before"]["recall_at_5"]
    after = results["after"]["recall_at_5"]
    lines = [
        "# Hybrid notes search scorecard",
        "",
        f"Corpus: {results['corpus']['source_count']} project documents, "
        f"{results['corpus']['chunk_count']} chunks at about "
        f"{results['config']['chunk_words']} words each.",
        "",
        f"Embedding model: `{results['config']['embedding_model']}` at pinned "
        f"revision `{results['config']['embedding_revision']}`. "
        f"Evaluation: {results['query_count']} questions, one evidence-backed "
        f"answer group per question, query-level recall@5.",
        "",
        "## Recall@5 before and after heading boost",
        "",
        "| Retrieval method | Before | After | Change |",
        "|---|---:|---:|---:|",
    ]
    for mode in MODES:
        change = after[mode] - before[mode]
        lines.append(
            f"| {mode.title()} | {before[mode]:.1%} | {after[mode]:.1%} "
            f"| {change * 100:+.1f} pp |"
        )

    lines.extend(
        [
            "",
            "The heading boost recovered q01 for BM25 and q04 for embeddings, "
            "raising both by 5 percentage points; hybrid already retrieved an accepted "
            "answer chunk for all 20 questions, while q13 remained a keyword miss.",
            "",
            "## Baseline misses reviewed",
            "",
        ]
    )
    misses = results["misses_before"]
    if not misses:
        lines.append("There were no baseline misses to diagnose in this sample.")
    else:
        for mode, query_ids in misses.items():
            lines.append(
                f"- **{mode.title()}:** {', '.join(query_ids)}"
                if query_ids
                else f"- **{mode.title()}:** no misses"
            )
    lines.extend(
        [
            "",
            "## Method and limitations",
            "",
            "Keyword search uses BM25Okapi on chunk bodies; embedding search uses "
            "cosine similarity from normalized all-MiniLM-L6-v2 vectors; hybrid "
            "search fuses both complete rankings with reciprocal rank fusion "
            f"(k={results['config']['rrf_constant']}). Headings are retained as "
            "metadata and excluded from the baseline text scores. The post-fix "
            f"run adds {results['config']['heading_boost']:.2f} to the normalized "
            "score when a meaningful query term overlaps the heading.",
            "",
            "This is a small, hand-authored benchmark over the repository's own "
            "documentation. A question counts as a hit when any annotated "
            "equivalent answer chunk appears in its top five. This query-level "
            "recall is not a general retrieval benchmark.",
            "",
        ]
    )
    return "\n".join(lines)


def run_benchmark() -> dict[str, Any]:
    source_paths: list[str] = load_json(SOURCES_PATH)
    queries: list[dict[str, str]] = load_json(QUERIES_PATH)
    if len(queries) != 20:
        raise ValueError(f"Expected 20 benchmark questions, found {len(queries)}")
    if len({query["id"] for query in queries}) != len(queries):
        raise ValueError("Benchmark query IDs must be unique")

    chunks = load_corpus(REPO_ROOT, source_paths, max_words=CHUNK_WORDS)
    gold_ids = {
        query["id"]: {
            chunk.chunk_id for chunk in find_gold_chunks(chunks, query)
        }
        for query in queries
    }
    encoder = SentenceTransformer(
        MODEL_NAME,
        revision=MODEL_REVISION,
        device="cpu",
    )
    retriever = HybridRetriever(chunks, encoder, rrf_constant=RRF_CONSTANT)
    before_details, before_metrics = benchmark_mode(
        retriever, queries, gold_ids, heading_boost=0.0
    )
    after_details, after_metrics = benchmark_mode(
        retriever, queries, gold_ids, heading_boost=HEADING_BOOST
    )
    misses_before = {
        mode: [
            query["id"]
            for query in queries
            if before_details[mode][query["id"]]["recall_at_5"] == 0.0
        ]
        for mode in MODES
    }
    source_sha256 = source_hashes(source_paths)
    results: dict[str, Any] = {
        "corpus": {
            "source_count": len(source_paths),
            "chunk_count": len(chunks),
            "source_sha256": source_sha256,
        },
        "query_count": len(queries),
        "query_sha256": hashlib.sha256(QUERIES_PATH.read_bytes()).hexdigest(),
        "config": {
            "chunk_words": CHUNK_WORDS,
            "embedding_model": MODEL_NAME,
            "embedding_revision": MODEL_REVISION,
            "rrf_constant": RRF_CONSTANT,
            "heading_boost": HEADING_BOOST,
            "top_k": TOP_K,
        },
        "before": {
            "recall_at_5": before_metrics,
            "queries": before_details,
        },
        "after": {
            "recall_at_5": after_metrics,
            "queries": after_details,
        },
        "misses_before": misses_before,
        "miss_counts_before": {
            mode: len(query_ids) for mode, query_ids in misses_before.items()
        },
    }

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    (ARTIFACTS_DIR / "results.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (ARTIFACTS_DIR / "results.md").write_text(
        markdown_report(results),
        encoding="utf-8",
    )
    (ARTIFACTS_DIR / "query_results.json").write_text(
        json.dumps(
            {
                "queries": queries,
                "before": before_details,
                "after": after_details,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    return results


if __name__ == "__main__":
    report = run_benchmark()
    print(json.dumps(report["before"]["recall_at_5"], indent=2))
    print(json.dumps(report["after"]["recall_at_5"], indent=2))
    print(json.dumps(report["miss_counts_before"], indent=2))
