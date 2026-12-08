import json
import subprocess
from pathlib import Path
from typing import Any

PROJECT_DIR = Path(__file__).resolve().parent
LLAMA_BIN_DIR = PROJECT_DIR / ".tools" / "llama.cpp-b13065"
BENCH_EXE = LLAMA_BIN_DIR / "llama-bench.exe"
RESULTS_DIR = PROJECT_DIR / "artifacts"
RESULTS_PATH = RESULTS_DIR / "speed.json"
MODEL_FILES = {
    "fp16": "qwen2.5-0.5b-instruct-fp16.gguf",
    "q8_0": "qwen2.5-0.5b-instruct-q8_0.gguf",
    "q4_k_m": "qwen2.5-0.5b-instruct-q4_k_m.gguf",
}
PROMPT_TOKENS = 512
GENERATION_TOKENS = 128
THREADS = 8
REPETITIONS = 3


def run_model(name: str, filename: str) -> dict[str, Any]:
    model_path = PROJECT_DIR / "models" / filename
    if not model_path.is_file():
        raise FileNotFoundError(f"GGUF model not found: {model_path}")

    command = [
        str(BENCH_EXE),
        "-m",
        str(model_path),
        "-p",
        str(PROMPT_TOKENS),
        "-n",
        str(GENERATION_TOKENS),
        "-r",
        str(REPETITIONS),
        "-t",
        str(THREADS),
        "-ngl",
        "0",
        "-o",
        "json",
    ]
    result = subprocess.run(
        command,
        cwd=LLAMA_BIN_DIR,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"llama-bench failed for {name} with exit code "
            f"{result.returncode}.\n{result.stderr}\n{result.stdout}"
        )

    rows = json.loads(result.stdout)
    prefill = next(
        (row for row in rows if row["n_prompt"] == PROMPT_TOKENS and row["n_gen"] == 0),
        None,
    )
    decode = next(
        (row for row in rows if row["n_prompt"] == 0 and row["n_gen"] == GENERATION_TOKENS),
        None,
    )
    if prefill is None or decode is None:
        raise ValueError(f"llama-bench output is missing expected cases for {name}.")

    return {
        "name": name,
        "model_file": filename,
        "model_size_bytes": model_path.stat().st_size,
        "prompt_tokens": PROMPT_TOKENS,
        "generation_tokens": GENERATION_TOKENS,
        "threads": THREADS,
        "repetitions": REPETITIONS,
        "prefill_tokens_per_second": prefill["avg_ts"],
        "prefill_stddev_tokens_per_second": prefill["stddev_ts"],
        "prefill_samples_tokens_per_second": prefill["samples_ts"],
        "decode_tokens_per_second": decode["avg_ts"],
        "decode_stddev_tokens_per_second": decode["stddev_ts"],
        "decode_samples_tokens_per_second": decode["samples_ts"],
        "llama_cpp_build": (
            f"{prefill['build_number']} ({prefill['build_commit']})"
        ),
        "cpu": prefill["cpu_info"].strip(),
        "backend": prefill["backends"],
        "raw_rows": rows,
        "command": command,
    }


def main() -> None:
    if not BENCH_EXE.is_file():
        raise FileNotFoundError(f"llama-bench not found: {BENCH_EXE}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    results = []
    for name, filename in MODEL_FILES.items():
        print(f"Benchmarking {name}...", flush=True)
        item = run_model(name, filename)
        results.append(item)
        print(
            f"{name}: prefill {item['prefill_tokens_per_second']:.2f} tok/s; "
            f"decode {item['decode_tokens_per_second']:.2f} tok/s",
            flush=True,
        )

    RESULTS_PATH.write_text(
        json.dumps(results, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Saved results to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
