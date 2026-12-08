from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
from analyze_logs import analyze
from service import ModelEndpoint, ModelProtocolError, OllamaClient


def test_log_analysis_groups_minutes_and_uses_nearest_rank_p95(tmp_path: Path) -> None:
    path = tmp_path / "requests.jsonl"
    records = [
        {
            "timestamp": f"2026-12-08T19:24:{second:02d}+00:00",
            "status": status,
            "total_time_ms": latency,
        }
        for second, status, latency in (
            (1, "success", 10),
            (10, "success", 20),
            (30, "error", 30),
            (40, "success", 40),
        )
    ]
    path.write_text(
        "".join(json.dumps(record) + "\n" for record in records),
        encoding="utf-8",
    )

    rows = analyze(path)

    assert rows == [
        {
            "minute": "2026-12-08T19:24:00+00:00",
            "requests": 4,
            "p95_latency_ms": 40.0,
            "errors": 1,
            "error_rate": 0.25,
            "fallbacks": 0,
        }
    ]


def test_log_analysis_rejects_malformed_records(tmp_path: Path) -> None:
    path = tmp_path / "bad.jsonl"
    path.write_text('{"timestamp":"not-a-date"}\n', encoding="utf-8")

    with pytest.raises(ValueError, match="invalid request log"):
        analyze(path)


@pytest.mark.asyncio
async def test_ollama_client_parses_streamed_content_and_usage() -> None:
    body = (
        b'{"message":{"role":"assistant","content":"Hello"}}\n'
        b'{"done":true,"prompt_eval_count":11,"eval_count":2}\n'
    )

    def handler(request):
        assert request.url.path == "/api/chat"
        request_body = json.loads(request.content)
        assert request_body["stream"] is True
        assert request_body["model"] == "test-model"
        return httpx.Response(200, content=body)

    client = OllamaClient(transport=httpx.MockTransport(handler))
    result = await client.generate(
        ModelEndpoint("test-model", "http://ollama.test"),
        [{"role": "user", "content": "Hi"}],
        max_tokens=8,
        timeout_seconds=1,
    )

    assert result.content == "Hello"
    assert result.prompt_tokens == 11
    assert result.output_tokens == 2
    assert result.time_to_first_token_ms >= 0


@pytest.mark.asyncio
async def test_ollama_client_rejects_truncated_stream() -> None:
    def handler(request):
        return httpx.Response(
            200,
            content=b'{"message":{"role":"assistant","content":"partial"}}\n',
        )

    client = OllamaClient(transport=httpx.MockTransport(handler))

    with pytest.raises(ModelProtocolError, match="before the done event"):
        await client.generate(
            ModelEndpoint("test-model", "http://ollama.test"),
            [{"role": "user", "content": "Hi"}],
            max_tokens=8,
            timeout_seconds=1,
        )
