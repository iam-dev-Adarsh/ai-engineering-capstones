from __future__ import annotations

import argparse
import json
from pathlib import Path

from hybrid_search import HybridRetriever, load_corpus
from run_benchmark import (
    HEADING_BOOST,
    MODEL_NAME,
    MODEL_REVISION,
    REPO_ROOT,
    ROOT,
    RRF_CONSTANT,
)
from sentence_transformers import SentenceTransformer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Search Markdown notes with BM25, embeddings, or hybrid RRF."
    )
    parser.add_argument("query", help="Question or phrase to search for")
    parser.add_argument(
        "--mode",
        choices=("keyword", "embedding", "hybrid"),
        default="hybrid",
        help="Ranking method (default: hybrid)",
    )
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument(
        "--notes-dir",
        type=Path,
        help="Optional Markdown folder; defaults to the curated project documents",
    )
    parser.add_argument(
        "--no-heading-boost",
        action="store_true",
        help="Disable the measured heading boost",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.top_k < 1:
        raise SystemExit("--top-k must be positive")

    if args.notes_dir is None:
        repo_root = REPO_ROOT
        source_paths: list[str] = json.loads(
            (ROOT / "sources.json").read_text(encoding="utf-8")
        )
    else:
        repo_root = args.notes_dir.resolve()
        if not repo_root.is_dir():
            raise FileNotFoundError(f"Notes directory does not exist: {repo_root}")
        source_paths = sorted(
            path.relative_to(repo_root).as_posix()
            for path in repo_root.rglob("*.md")
            if path.is_file()
        )
        if not source_paths:
            raise FileNotFoundError(f"No Markdown files found under {repo_root}")

    chunks = load_corpus(repo_root, source_paths)
    encoder = SentenceTransformer(
        MODEL_NAME,
        revision=MODEL_REVISION,
        device="cpu",
    )
    retriever = HybridRetriever(chunks, encoder, rrf_constant=RRF_CONSTANT)
    boost = 0.0 if args.no_heading_boost else HEADING_BOOST
    results = retriever.rank(
        args.query,
        args.mode,
        top_k=args.top_k,
        heading_boost=boost,
    )

    for rank, chunk in enumerate(results, start=1):
        print(f"{rank}. {chunk.source_path} — {chunk.heading_path}")
        print(chunk.content)
        print()


if __name__ == "__main__":
    main()
