from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
from datasets import load_dataset

PROJECT_DIR = Path(__file__).parent
DEFAULT_PID_FILE = PROJECT_DIR / ".runtime" / "main-server.json"
DEFAULT_OUTPUT = PROJECT_DIR / "artifacts" / "load_results.json"


def find_ollama() -> str | None:
    configured = os.getenv("OLLAMA_BIN") or shutil.which("ollama")
    if configured:
        return configured
    if os.name == "nt":
        default = Path(os.getenv("LOCALAPPDATA", "")) / "Programs" / "Ollama" / "ollama.exe"
        if default.is_file():
            return str(default)
    return None


def load_instructions(limit: int) -> list[dict[str, str]]:
    rows = load_dataset("databricks/databricks-dolly-15k", split="train")
    instructions: list[dict[str, str]] = []
    for row in rows:
        instruction = str(row.get("instruction") or "").strip()
        context = str(row.get("context") or "").strip()
        if not instruction:
            continue
        prompt = f"{instruction}\n\nContext:\n{context}" if context else instruction
        instructions.append({"prompt": prompt})
        if len(instructions) == limit:
            break
    if len(instructions) != limit:
        raise RuntimeError(f"Dataset returned {len(instructions)} usable rows; expected {limit}")
    return instructions


def read_server_record(pid_file: Path) -> tuple[int, str]:
    if not pid_file.exists():
        raise FileNotFoundError(
            f"Missing server PID file {pid_file}; start both local servers first."
        )
    data = json.loads(pid_file.read_text(encoding="utf-8-sig"))
    pid = int(data["pid"])
    host = str(data["host"])
    if pid <= 0 or not host:
        raise ValueError(f"Invalid server record in {pid_file}")
    return pid, host


def server_is_ready(host: str) -> bool:
    try:
        request = urllib.request.Request(f"http://{host}/api/tags")
        with urllib.request.urlopen(request, timeout=1) as response:
            return response.status == 200
    except (urllib.error.URLError, TimeoutError, OSError):
        return False


def stop_recorded_server(pid_file: Path, host: str) -> None:
    pid, recorded_host = read_server_record(pid_file)
    if recorded_host != host:
        raise ValueError(
            f"PID file is for {recorded_host}, not the requested main server {host}"
        )
    if not server_is_ready(host):
        raise RuntimeError(f"Main server at {host} was not responding before outage")
    os.kill(pid, signal.SIGTERM)
    deadline = time.monotonic() + 15
    while server_is_ready(host) and time.monotonic() < deadline:
        time.sleep(0.2)
    if server_is_ready(host):
        raise RuntimeError(f"Main server at {host} did not stop after signaling PID {pid}")


def restart_recorded_server(pid_file: Path, host: str, ollama: str) -> int:
    env = os.environ.copy()
    env["OLLAMA_HOST"] = host
    log_path = PROJECT_DIR / ".runtime" / "main-server.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    creation_flags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    with log_path.open("a", encoding="utf-8") as log:
        process = subprocess.Popen(
            [ollama, "serve"],
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            creationflags=creation_flags,
        )
    pid_file.write_text(
        json.dumps({"pid": process.pid, "host": host}, indent=2) + "\n",
        encoding="utf-8",
    )
    deadline = time.monotonic() + 90
    while time.monotonic() < deadline:
        if server_is_ready(host):
            return process.pid
        if process.poll() is not None:
            raise RuntimeError(
                f"Restarted Ollama server exited with code {process.returncode}; "
                f"see {log_path}"
            )
        time.sleep(1)
    raise TimeoutError(f"Restarted Ollama server did not become ready at {host}")


async def replay(
    args: argparse.Namespace, prompts: list[dict[str, str]]
) -> list[dict[str, Any]]:
    queue: asyncio.Queue[tuple[int, dict[str, str]]] = asyncio.Queue()
    for index, item in enumerate(prompts):
        queue.put_nowait((index, item))
    results: list[dict[str, Any] | None] = [None] * len(prompts)
    started_count = 0
    started_lock = asyncio.Lock()
    outage_trigger = asyncio.Event()
    outage_at = args.outage_after

    async def worker(client: httpx.AsyncClient) -> None:
        nonlocal started_count
        while True:
            try:
                index, item = queue.get_nowait()
            except asyncio.QueueEmpty:
                return
            try:
                async with started_lock:
                    started_count += 1
                    if outage_at and started_count >= outage_at:
                        outage_trigger.set()
                started = time.perf_counter()
                try:
                    response = await client.post(
                        f"{args.service_url.rstrip('/')}/v1/chat/completions",
                        json={
                            "user": f"dolly-{index:03d}",
                            "messages": [{"role": "user", "content": item["prompt"]}],
                            "max_tokens": args.max_tokens,
                        },
                    )
                    elapsed_ms = round((time.perf_counter() - started) * 1000, 3)
                    response_data = response.json() if response.is_success else {}
                    results[index] = {
                        "index": index,
                        "status_code": response.status_code,
                        "success": response.is_success,
                        "latency_ms": elapsed_ms,
                        "model": response_data.get("model"),
                        "fallback": response_data.get("fallback", False),
                    }
                except httpx.RequestError as error:
                    elapsed_ms = round((time.perf_counter() - started) * 1000, 3)
                    results[index] = {
                        "index": index,
                        "status_code": 0,
                        "success": False,
                        "latency_ms": elapsed_ms,
                        "model": None,
                        "fallback": False,
                        "error_type": type(error).__name__,
                    }
            finally:
                queue.task_done()

    async def outage() -> None:
        if not outage_at:
            return
        await outage_trigger.wait()
        await asyncio.to_thread(stop_recorded_server, args.pid_file, args.main_host)
        await asyncio.sleep(args.outage_seconds)
        await asyncio.to_thread(
            restart_recorded_server, args.pid_file, args.main_host, args.ollama
        )

    timeout = httpx.Timeout(args.request_timeout)
    async with httpx.AsyncClient(timeout=timeout) as client:
        workers = [
            asyncio.create_task(worker(client))
            for _ in range(min(args.concurrency, len(prompts)))
        ]
        outage_task = asyncio.create_task(outage())
        await asyncio.gather(*workers, outage_task)

    return [result for result in results if result is not None]


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Replay a pinned-size Dolly sample and stop the main Ollama server mid-run."
    )
    parser.add_argument("--limit", type=int, default=300)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--request-timeout", type=float, default=45)
    parser.add_argument("--outage-after", type=int, default=150)
    parser.add_argument("--outage-seconds", type=int, default=60)
    parser.add_argument("--service-url", default="http://127.0.0.1:8000")
    parser.add_argument("--main-host", default="127.0.0.1:11436")
    parser.add_argument("--pid-file", type=Path, default=DEFAULT_PID_FILE)
    parser.add_argument("--ollama", default=find_ollama())
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if args.limit < 1 or args.concurrency < 1:
        parser.error("--limit and --concurrency must be positive")
    if not 0 < args.outage_after < args.limit:
        parser.error("--outage-after must be between zero and --limit")
    if args.outage_seconds != 60:
        parser.error("The capstone outage interval is fixed at exactly 60 seconds")
    if not args.ollama:
        parser.error("Ollama not found; set OLLAMA_BIN or add ollama.exe to PATH")

    prompts = load_instructions(args.limit)
    results = asyncio.run(replay(args, prompts))
    successes = sum(result["success"] for result in results)
    output = {
        "dataset": "databricks/databricks-dolly-15k",
        "rows_requested": args.limit,
        "rows_replayed": len(results),
        "outage_seconds": args.outage_seconds,
        "outage_trigger_after_started_requests": args.outage_after,
        "successes": successes,
        "success_rate": successes / len(results) if results else 0.0,
        "meets_99_percent_target": bool(results) and successes / len(results) >= 0.99,
        "generated_at": datetime.now(UTC).isoformat(),
        "requests": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in output.items() if key != "requests"}, indent=2))
    if len(results) != args.limit or not output["meets_99_percent_target"]:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
