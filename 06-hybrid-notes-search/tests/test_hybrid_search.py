import numpy as np
import pytest
from hybrid_search import (
    Chunk,
    HybridRetriever,
    chunk_markdown,
    find_gold_chunk,
    find_gold_chunks,
    heading_overlap,
    plain_text,
    recall_at_k,
    reciprocal_rank_fusion,
)


class TinyEncoder:
    def encode(
        self,
        sentences,
        *,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
        batch_size=32,
    ):
        vectors = []
        for sentence in sentences:
            lowered = sentence.lower()
            vectors.append(
                [
                    float("alpha" in lowered),
                    float("beta" in lowered),
                    float("gamma" in lowered),
                ]
            )
        values = np.asarray(vectors, dtype=np.float32)
        if normalize_embeddings:
            norms = np.linalg.norm(values, axis=1, keepdims=True)
            values = values / np.maximum(norms, 1e-12)
        return values


def test_chunker_preserves_file_heading_and_word_limit():
    markdown = (
        "# Project\n"
        "intro words are ignored before a section\n"
        "## Retrieval\n"
        "alpha beta gamma delta epsilon zeta\n"
        "### Dense search\n"
        "one two three four five six\n"
    )

    chunks = chunk_markdown("notes/search.md", markdown, max_words=3)

    assert chunks
    assert all(chunk.source_path == "notes/search.md" for chunk in chunks)
    assert all(chunk.word_count <= 3 for chunk in chunks)
    retrieval_chunks = [chunk for chunk in chunks if chunk.heading == "Retrieval"]
    dense_chunks = [chunk for chunk in chunks if chunk.heading == "Dense search"]
    assert len(retrieval_chunks) == 2
    assert retrieval_chunks[0].heading_path == "Project / Retrieval"
    assert dense_chunks[0].heading_path == "Project / Retrieval / Dense search"


def test_plain_text_keeps_link_labels_and_table_values():
    value = plain_text("[BM25](https://example.com) | **Recall**")
    assert value == "BM25 Recall"


def test_reciprocal_rank_fusion_rewards_consensus():
    scores = reciprocal_rank_fusion([[0, 1, 2], [1, 0, 2]])
    assert scores[0] == pytest.approx(scores[1])
    assert scores[1] > scores[2]


def test_heading_overlap_uses_specific_heading_terms():
    chunk = Chunk(
        chunk_id="abc",
        source_path="notes.md",
        heading="KV-cache calculation",
        heading_path="Report / KV-cache calculation",
        content="The allocation is 384 MiB.",
        word_count=5,
    )
    assert heading_overlap("How was the KV cache calculated?", chunk)
    assert not heading_overlap("What was the final accuracy?", chunk)


def test_recall_at_k_accepts_any_equivalent_answer_chunk():
    assert recall_at_k(["a", "b", "c"], {"b", "d"}, k=2) == 1.0
    assert recall_at_k(["a", "b", "c"], {"d", "e"}, k=2) == 0.0
    with pytest.raises(ValueError, match="relevant chunk"):
        recall_at_k(["a"], set())


def test_gold_resolver_matches_source_heading_and_evidence():
    chunk = Chunk(
        chunk_id="evidence",
        source_path="notes/results.md",
        heading="Results",
        heading_path="Report / Results",
        content="The validation loss was 1.587.",
        word_count=5,
    )
    query = {
        "id": "q1",
        "gold_source_path": "notes/results.md",
        "gold_heading": "Results",
        "answer_evidence": "1.587",
    }

    assert find_gold_chunk([chunk], query) == chunk


def test_gold_resolver_accepts_duplicate_answer_evidence():
    chunks = [
        Chunk("a", "notes.md", "Summary", "Notes / Summary", "Accuracy: 73%.", 2),
        Chunk("b", "results.md", "Results", "Report / Results", "Accuracy: 73%.", 2),
    ]
    query = {
        "id": "q1",
        "gold_source_path": "notes.md",
        "gold_heading": "Summary",
        "answer_evidence": "73%",
        "alternative_gold_chunks": [
            {
                "gold_source_path": "results.md",
                "gold_heading": "Results",
                "answer_evidence": "73%",
            }
        ],
    }

    assert {chunk.chunk_id for chunk in find_gold_chunks(chunks, query)} == {"a", "b"}


def test_all_retrievers_return_ranked_chunks_and_heading_boost_can_rerank():
    chunks = [
        Chunk("a", "notes.md", "Topic", "Notes / Topic", "alpha text", 2),
        Chunk("b", "notes.md", "Other", "Notes / Other", "beta text", 2),
        Chunk("c", "notes.md", "Third", "Notes / Third", "gamma text", 2),
    ]
    retriever = HybridRetriever(chunks, TinyEncoder())

    for mode in ("keyword", "embedding", "hybrid"):
        assert len(retriever.rank("alpha", mode, top_k=2)) == 2
    assert retriever.rank("beta", "keyword", heading_boost=0.1)[0].chunk_id == "b"
