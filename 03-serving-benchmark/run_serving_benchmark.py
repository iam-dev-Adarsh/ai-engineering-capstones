import argparse
import asyncio
import json
import math
import statistics
import time
from collections.abc import Callable, Coroutine
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from openai import AsyncOpenAI
from openai.types.chat import ChatCompletionChunk

PROJECT_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = PROJECT_DIR / "artifacts"
CONCURRENCY_LEVELS = (1, 2, 4, 8)
MAX_OUTPUT_TOKENS = 48
TIMEOUT_SECONDS = 600.0
API_KEY = "local"
SYSTEM_PROMPT = "Answer in one concise, useful sentence without a greeting."
PROMPT_TOPICS = (
    "organizing a busy workday",
    "keeping passwords secure",
    "reducing food waste at home",
    "learning a new technical skill",
    "preparing for a job interview",
    "making a clear project update",
    "saving energy in an apartment",
    "debugging a confusing software issue",
    "planning a weekend trip",
    "building a consistent exercise habit",
)
CACHE_PROMPT_SEED = (
    "You are a concise and accurate assistant. Follow the user's request directly. "
    "Use plain language, avoid unnecessary introductions, and do not invent facts. "
)


def percentile(values: list[float], quantile: float) -> float:
    ordered = sorted(values)
    index = max(0, math.ceil(quantile * len(ordered)) - 1)
    return ordered[index]


def summarize_requests(requests: list[dict[str, Any]], wall_seconds: float) -> dict[str, Any]:
    ttft = [request["time_to_first_token_ms"] for request in requests]
    total = [request["total_time_ms"] for request in requests]
    output_tokens = sum(request["completion_tokens"] for request in requests)
    return {
        "request_count": len(requests),
        "wall_time_seconds": wall_seconds,
        "output_tokens": output_tokens,
        "throughput_tokens_per_second": output_tokens / wall_seconds,
        "ttft_p50_ms": statistics.median(ttft),
        "ttft_p99_ms": percentile(ttft, 0.99),
        "total_latency_p50_ms": statistics.median(total),
        "total_latency_p99_ms": percentile(total, 0.99),
    }


def aggregate_summaries(
    summaries: list[dict[str, Any]],
    group_key: str,
    group_values: tuple[int | str, ...],
) -> list[dict[str, Any]]:
    measurements = (
        "ttft_p50_ms",
        "ttft_p99_ms",
        "total_latency_p50_ms",
        "total_latency_p99_ms",
        "throughput_tokens_per_second",
    )
    aggregates = []
    for group_value in group_values:
        matching = [item for item in summaries if item[group_key] == group_value]
        if not matching:
            continue
        aggregate = {group_key: group_value}
        for measurement in measurements:
            aggregate[f"median_{measurement}"] = statistics.median(
                item[measurement] for item in matching
            )
        aggregates.append(aggregate)
    return aggregates


def request_json(url: str, body: dict[str, Any]) -> dict[str, Any]:
    request = Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {API_KEY}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urlopen(request, timeout=30) as response:
            data = json.loads(response.read().decode("utf-8"))
    except (HTTPError, URLError, TimeoutError) as error:
        raise RuntimeError(f"Local llama-server request failed for {url}: {error}") from error
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object from {url}.")
    return data


def tokenize(server_root: str, text: str) -> list[int]:
    result = request_json(
        f"{server_root}/tokenize",
        {"content": text, "add_special": False, "parse_special": False},
    )
    tokens = result.get("tokens")
    if not isinstance(tokens, list) or not all(isinstance(token, int) for token in tokens):
        raise ValueError("llama-server /tokenize returned an invalid token list.")
    return tokens


def detokenize(server_root: str, tokens: list[int]) -> str:
    result = request_json(f"{server_root}/detokenize", {"tokens": tokens})
    content = result.get("content")
    if not isinstance(content, str):
        raise ValueError("llama-server /detokenize did not return text content.")
    return content


def make_exact_token_prompt(server_root: str, token_count: int) -> str:
    candidate = CACHE_PROMPT_SEED * (token_count + 10)
    tokens = tokenize(server_root, candidate)
    if len(tokens) < token_count:
        raise ValueError("Cache prompt seed did not produce enough tokens.")
    prompt = detokenize(server_root, tokens[:token_count])
    actual_count = len(tokenize(server_root, prompt))
    if actual_count != token_count:
        raise ValueError(
            f"Could not round-trip the requested {token_count}-token prompt; "
            f"the server counted {actual_count}."
        )
    return prompt


def make_prompts(count: int) -> list[str]:
    return [
        f"Give one practical tip for {PROMPT_TOPICS[index % len(PROMPT_TOPICS)]}. "
        f"Use no more than 20 words. Benchmark item {index + 1:03d}."
        for index in range(count)
    ]


async def stream_request(
    client: AsyncOpenAI,
    model: str,
    user_prompt: str,
    *,
    system_prompt: str = SYSTEM_PROMPT,
    max_tokens: int = MAX_OUTPUT_TOKENS,
    run: int,
    concurrency: int,
    request_number: int,
) -> dict[str, Any]:
    started = time.perf_counter()
    first_content_at: float | None = None
    last_content_at: float | None = None
    completion_tokens: int | None = None
    content_parts = 0

    stream = await client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        max_tokens=max_tokens,
        temperature=0,
        stream=True,
        stream_options={"include_usage": True},
    )
    async for chunk in stream:
        if not isinstance(chunk, ChatCompletionChunk):
            raise TypeError("OpenAI SDK returned an unexpected streaming chunk.")
        if chunk.choices:
            content = chunk.choices[0].delta.content
            if content:
                now = time.perf_counter()
                if first_content_at is None:
                    first_content_at = now
                last_content_at = now
                content_parts += 1
        if chunk.usage is not None:
            completion_tokens = chunk.usage.completion_tokens

    finished = time.perf_counter()
    if first_content_at is None or last_content_at is None:
        raise ValueError("The model stream completed without any output content.")
    if completion_tokens is None or completion_tokens <= 0:
        raise ValueError(
            "The server did not include completion-token usage; "
            "start the matching llama.cpp server version and retry."
        )

    decode_seconds = last_content_at - first_content_at
    decode_tokens_per_second = (
        (completion_tokens - 1) / decode_seconds
        if completion_tokens > 1 and decode_seconds > 0
        else None
    )
    return {
        "run": run,
        "concurrency": concurrency,
        "request_number": request_number,
        "time_to_first_token_ms": (first_content_at - started) * 1000,
        "total_time_ms": (finished - started) * 1000,
        "completion_tokens": completion_tokens,
        "stream_content_chunks": content_parts,
        "decode_tokens_per_second": decode_tokens_per_second,
    }


async def get_model_id(client: AsyncOpenAI) -> str:
    models = await client.models.list()
    if not models.data:
        raise ValueError("llama-server returned no available model IDs.")
    return models.data[0].id


def make_load_worker(
    client: AsyncOpenAI,
    model: str,
    queue: asyncio.Queue[tuple[int, str]],
    results: list[dict[str, Any]],
    run: int,
    concurrency: int,
) -> Callable[[], Coroutine[Any, Any, None]]:
    async def worker() -> None:
        while True:
            try:
                number, prompt = queue.get_nowait()
            except asyncio.QueueEmpty:
                return
            results.append(
                await stream_request(
                    client,
                    model,
                    prompt,
                    run=run,
                    concurrency=concurrency,
                    request_number=number,
                )
            )
            queue.task_done()

    return worker


async def run_load_suite(
    client: AsyncOpenAI,
    model: str,
    request_count: int,
    run_count: int,
    results_filename: str,
) -> dict[str, Any]:
    summaries = []
    all_requests = []
    for concurrency in CONCURRENCY_LEVELS:
        for run in range(1, run_count + 1):
            queue: asyncio.Queue[tuple[int, str]] = asyncio.Queue()
            for number, prompt in enumerate(make_prompts(request_count), start=1):
                queue.put_nowait((number, prompt))
            requests: list[dict[str, Any]] = []
            started = time.perf_counter()
            await asyncio.gather(
                *(
                    make_load_worker(
                        client,
                        model,
                        queue,
                        requests,
                        run,
                        concurrency,
                    )()
                    for _ in range(min(concurrency, request_count))
                )
            )
            wall_seconds = time.perf_counter() - started
            summary = summarize_requests(requests, wall_seconds)
            summary.update({"run": run, "concurrency": concurrency})
            summaries.append(summary)
            all_requests.extend(requests)
            save_results(
                results_filename,
                {
                    "suite": "concurrent-load",
                    "status": "in_progress",
                    "model": model,
                    "request_count_per_run": request_count,
                    "runs": run_count,
                    "concurrency_levels": list(CONCURRENCY_LEVELS),
                    "max_output_tokens": MAX_OUTPUT_TOKENS,
                    "summaries": summaries,
                    "medians_across_runs": aggregate_summaries(
                        summaries,
                        "concurrency",
                        CONCURRENCY_LEVELS,
                    ),
                    "requests": all_requests,
                },
            )
            print(
                f"load concurrency={concurrency}, run={run}: "
                f"TTFT p50={summary['ttft_p50_ms']:.1f} ms, "
                f"p99={summary['ttft_p99_ms']:.1f} ms, "
                f"throughput={summary['throughput_tokens_per_second']:.2f} tok/s",
                flush=True,
            )
    return {
        "suite": "concurrent-load",
        "status": "complete",
        "model": model,
        "request_count_per_run": request_count,
        "runs": run_count,
        "concurrency_levels": list(CONCURRENCY_LEVELS),
        "max_output_tokens": MAX_OUTPUT_TOKENS,
        "summaries": summaries,
        "medians_across_runs": aggregate_summaries(
            summaries,
            "concurrency",
            CONCURRENCY_LEVELS,
        ),
        "requests": all_requests,
    }


async def run_cache_suite(
    client: AsyncOpenAI,
    model: str,
    server_root: str,
    mode: str,
    run_count: int,
    samples_per_run: int,
    token_count: int,
) -> dict[str, Any]:
    system_prompt = make_exact_token_prompt(server_root, token_count)
    sample_prompt = "In one sentence, explain why reproducible benchmarks matter."
    summaries = []
    all_requests = []
    for run in range(1, run_count + 1):
        await stream_request(
            client,
            model,
            sample_prompt,
            system_prompt=system_prompt,
            run=run,
            concurrency=1,
            request_number=0,
        )
        requests = []
        started = time.perf_counter()
        for number in range(1, samples_per_run + 1):
            requests.append(
                await stream_request(
                    client,
                    model,
                    sample_prompt,
                    system_prompt=system_prompt,
                    run=run,
                    concurrency=1,
                    request_number=number,
                )
            )
        wall_seconds = time.perf_counter() - started
        summary = summarize_requests(requests, wall_seconds)
        summary.update({"run": run, "cache_mode": mode})
        summaries.append(summary)
        all_requests.extend(requests)
        print(
            f"cache {mode}, run={run}: "
            f"TTFT p50={summary['ttft_p50_ms']:.1f} ms, "
            f"p99={summary['ttft_p99_ms']:.1f} ms",
            flush=True,
        )
    return {
        "suite": "prompt-cache",
        "model": model,
        "cache_mode": mode,
        "system_prompt_tokens": token_count,
        "samples_per_run": samples_per_run,
        "runs": run_count,
        "max_output_tokens": MAX_OUTPUT_TOKENS,
        "summaries": summaries,
        "medians_across_runs": aggregate_summaries(
            summaries,
            "cache_mode",
            (mode,),
        ),
        "requests": all_requests,
    }


def save_results(filename: str, results: dict[str, Any]) -> None:
    if Path(filename).name != filename:
        raise ValueError("Result filename must not include a directory path.")
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    path = ARTIFACTS_DIR / filename
    path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Saved results to {path}")


async def main_async(args: argparse.Namespace) -> None:
    base_url = args.base_url.rstrip("/")
    server_root = base_url.removesuffix("/v1")
    client = AsyncOpenAI(
        base_url=base_url,
        api_key=API_KEY,
        timeout=TIMEOUT_SECONDS,
        max_retries=0,
    )
    try:
        model = await get_model_id(client)
        if args.suite == "load":
            output_filename = args.output or f"serving-load-{args.label}.json"
            result = await run_load_suite(
                client,
                model,
                args.requests,
                args.runs,
                output_filename,
            )
            result["model_label"] = args.label
            save_results(output_filename, result)
            return

        result = await run_cache_suite(
            client,
            model,
            server_root,
            args.cache_mode,
            args.runs,
            args.cache_samples,
            args.system_tokens,
        )
        save_results(f"prompt-cache-{args.cache_mode}.json", result)
    finally:
        await client.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Measure local llama-server streaming latency and throughput."
    )
    parser.add_argument("suite", choices=("load", "cache"))
    parser.add_argument(
        "--base-url",
        default="http://127.0.0.1:8080/v1",
        help="OpenAI-compatible llama-server base URL.",
    )
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--requests", type=int, default=100)
    parser.add_argument("--cache-samples", type=int, default=10)
    parser.add_argument("--system-tokens", type=int, default=1500)
    parser.add_argument(
        "--label",
        default="q4_k_m",
        help="Short model label used in the default load-results filename.",
    )
    parser.add_argument(
        "--output",
        help="Output JSON filename under artifacts/ for the load suite.",
    )
    parser.add_argument(
        "--cache-mode",
        choices=("on", "off"),
        help="Declare the cache mode used to start the server for the cache suite.",
    )
    args = parser.parse_args()
    if args.runs < 1 or args.requests < 1 or args.cache_samples < 1:
        parser.error("--runs, --requests, and --cache-samples must be positive.")
    if args.system_tokens < 1:
        parser.error("--system-tokens must be positive.")
    if args.suite == "cache" and args.cache_mode is None:
        parser.error("cache suite requires --cache-mode on or --cache-mode off.")
    return args


if __name__ == "__main__":
    try:
        asyncio.run(main_async(parse_args()))
    except (OSError, RuntimeError, TypeError, ValueError) as error:
        raise SystemExit(f"Benchmark failed: {error}") from error
