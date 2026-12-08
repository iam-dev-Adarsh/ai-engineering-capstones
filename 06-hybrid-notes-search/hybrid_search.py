from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
from rank_bm25 import BM25Okapi

TOKEN_PATTERN = re.compile(r"[a-z0-9]+", flags=re.IGNORECASE)
HEADING_STOPWORDS = {
    "a",
    "an",
    "and",
    "at",
    "by",
    "for",
    "from",
    "how",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "the",
    "this",
    "to",
    "was",
    "what",
    "which",
    "with",
    "results",
    "project",
    "capstone",
    "model",
    "models",
    "local",
}


class TextEncoder(Protocol):
    def encode(
        self,
        sentences: list[str],
        *,
        convert_to_numpy: bool = True,
        normalize_embeddings: bool = True,
        show_progress_bar: bool = False,
        batch_size: int = 32,
    ) -> np.ndarray: ...


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    source_path: str
    heading: str
    heading_path: str
    content: str
    word_count: int


def tokenize(text: str) -> list[str]:
    return [match.lower() for match in TOKEN_PATTERN.findall(text)]


def plain_text(markdown: str) -> str:
    text = re.sub(r"!\[([^\]]*)\]\([^)]+\)", r"\1", markdown)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"[`*_~]", "", text)
    text = re.sub(r"(?m)^\s*\|?[-:| ]+\|?\s*$", " ", text)
    text = text.replace("|", " ")
    return re.sub(r"\s+", " ", text).strip()


def _chunks_for_section(
    source_path: str,
    heading: str,
    heading_path: str,
    section_index: int,
    body: str,
    max_words: int,
) -> list[Chunk]:
    content = plain_text(body)
    words = content.split()
    if not words:
        return []

    chunks: list[Chunk] = []
    for chunk_index, start in enumerate(range(0, len(words), max_words)):
        text = " ".join(words[start : start + max_words])
        chunk_id = hashlib.sha256(
            (
                f"{source_path}\0{heading_path}\0{section_index}\0"
                f"{chunk_index}\0{text}"
            ).encode()
        ).hexdigest()[:16]
        chunks.append(
            Chunk(
                chunk_id=chunk_id,
                source_path=source_path,
                heading=heading,
                heading_path=heading_path,
                content=text,
                word_count=len(text.split()),
            )
        )
    return chunks


def chunk_markdown(
    source_path: str, markdown: str, max_words: int = 300
) -> list[Chunk]:
    if max_words < 1:
        raise ValueError("max_words must be positive")

    heading_stack: list[str] = []
    heading_levels: list[int] = []
    current_lines: list[str] = []
    sections: list[tuple[str, str, str]] = []

    def flush_section() -> None:
        if not heading_stack:
            title = Path(source_path).stem.replace("-", " ")
            path = title
        else:
            title = heading_stack[-1]
            path = " / ".join(heading_stack)
        sections.append((title, path, "\n".join(current_lines)))
        current_lines.clear()

    for line in markdown.splitlines():
        match = re.match(r"^(#{1,6})\s+(.+?)\s*#*\s*$", line)
        if not match:
            current_lines.append(line)
            continue

        if current_lines or heading_stack:
            flush_section()

        level = len(match.group(1))
        title = match.group(2).strip()
        while heading_levels and heading_levels[-1] >= level:
            heading_levels.pop()
            heading_stack.pop()
        heading_levels.append(level)
        heading_stack.append(title)

    if current_lines or heading_stack:
        flush_section()

    chunks: list[Chunk] = []
    for section_index, (heading, heading_path, body) in enumerate(sections):
        chunks.extend(
            _chunks_for_section(
                source_path,
                heading,
                heading_path,
                section_index,
                body,
                max_words,
            )
        )
    return chunks


def load_corpus(
    repo_root: Path, source_paths: list[str], max_words: int = 300
) -> list[Chunk]:
    chunks: list[Chunk] = []
    for source_path in source_paths:
        resolved = (repo_root / source_path).resolve()
        if not resolved.is_relative_to(repo_root.resolve()):
            raise ValueError(f"Corpus source escapes repository root: {source_path}")
        if not resolved.is_file():
            raise FileNotFoundError(f"Corpus source does not exist: {source_path}")
        markdown = resolved.read_text(encoding="utf-8")
        chunks.extend(chunk_markdown(source_path, markdown, max_words))
    if not chunks:
        raise ValueError("No non-empty markdown chunks were produced")
    return chunks


def reciprocal_rank_fusion(
    rankings: list[list[int]], constant: int = 60
) -> dict[int, float]:
    if constant < 1:
        raise ValueError("RRF constant must be positive")
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (constant + rank)
    return scores


def normalize_scores(scores: np.ndarray) -> np.ndarray:
    values = np.asarray(scores, dtype=np.float64)
    minimum = float(values.min())
    span = float(values.max() - minimum)
    if span == 0:
        return np.zeros_like(values)
    return (values - minimum) / span


def heading_overlap(query: str, chunk: Chunk) -> bool:
    query_terms = set(tokenize(query)) - HEADING_STOPWORDS
    heading_terms = set(tokenize(chunk.heading_path)) - HEADING_STOPWORDS
    return bool(query_terms & heading_terms)


class HybridRetriever:
    def __init__(
        self,
        chunks: list[Chunk],
        encoder: TextEncoder,
        rrf_constant: int = 60,
    ) -> None:
        if not chunks:
            raise ValueError("At least one chunk is required")
        self.chunks = chunks
        self.encoder = encoder
        self.rrf_constant = rrf_constant
        self.bm25 = BM25Okapi([tokenize(chunk.content) for chunk in chunks])
        self.embeddings = np.asarray(
            encoder.encode(
                [chunk.content for chunk in chunks],
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=True,
                batch_size=32,
            ),
            dtype=np.float32,
        )
        if self.embeddings.ndim != 2 or self.embeddings.shape[0] != len(chunks):
            raise ValueError("Encoder returned an unexpected embedding matrix shape")

    def _ranking(self, scores: np.ndarray) -> list[int]:
        return sorted(
            range(len(self.chunks)),
            key=lambda index: (-float(scores[index]), self.chunks[index].chunk_id),
        )

    def rank(
        self,
        query: str,
        mode: str,
        top_k: int = 5,
        heading_boost: float = 0.0,
    ) -> list[Chunk]:
        if mode not in {"keyword", "embedding", "hybrid"}:
            raise ValueError(f"Unknown retrieval mode: {mode}")
        if top_k < 1:
            raise ValueError("top_k must be positive")
        if heading_boost < 0:
            raise ValueError("heading_boost cannot be negative")

        query_tokens = tokenize(query)
        keyword_scores = np.asarray(
            self.bm25.get_scores(query_tokens), dtype=np.float64
        )
        query_embedding = np.asarray(
            self.encoder.encode(
                [query],
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
                batch_size=1,
            )[0],
            dtype=np.float32,
        )
        embedding_scores = self.embeddings @ query_embedding
        keyword_ranking = self._ranking(keyword_scores)
        embedding_ranking = self._ranking(embedding_scores)
        fused_scores = reciprocal_rank_fusion(
            [keyword_ranking, embedding_ranking],
            constant=self.rrf_constant,
        )

        score_by_mode = {
            "keyword": keyword_scores,
            "embedding": embedding_scores,
            "hybrid": np.asarray(
                [fused_scores.get(index, 0.0) for index in range(len(self.chunks))],
                dtype=np.float64,
            ),
        }
        scores = score_by_mode[mode]
        if heading_boost:
            scores = normalize_scores(scores)
            scores += np.asarray(
                [
                    heading_boost if heading_overlap(query, chunk) else 0.0
                    for chunk in self.chunks
                ],
                dtype=np.float64,
            )
        ranked = self._ranking(scores)
        return [self.chunks[index] for index in ranked[:top_k]]


def find_gold_chunk(chunks: list[Chunk], query: dict[str, str]) -> Chunk:
    source_path = query["gold_source_path"]
    heading = query["gold_heading"]
    evidence = plain_text(query["answer_evidence"]).casefold()
    matching = [
        chunk
        for chunk in chunks
        if chunk.source_path == source_path
        and chunk.heading == heading
        and evidence in chunk.content.casefold()
    ]
    if len(matching) != 1:
        raise ValueError(
            f"{query['id']} should resolve to exactly one evidence chunk; "
            f"found {len(matching)} for {source_path} / {heading}"
        )
    return matching[0]


def find_gold_chunks(chunks: list[Chunk], query: dict) -> list[Chunk]:
    references = [
        {
            "id": query["id"],
            "gold_source_path": query["gold_source_path"],
            "gold_heading": query["gold_heading"],
            "answer_evidence": query["answer_evidence"],
        },
    ]
    references.extend(
        {"id": query["id"], **reference}
        for reference in query.get("alternative_gold_chunks", [])
    )
    matches = [find_gold_chunk(chunks, reference) for reference in references]
    unique = {chunk.chunk_id: chunk for chunk in matches}
    return list(unique.values())


def recall_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int = 5) -> float:
    if not relevant_ids:
        raise ValueError("At least one relevant chunk is required")
    if k < 1:
        raise ValueError("k must be positive")
    return float(bool(set(retrieved_ids[:k]) & relevant_ids))
