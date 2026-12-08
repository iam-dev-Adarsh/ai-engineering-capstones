import json
import re
import subprocess
from pathlib import Path
from typing import Any

PROJECT_DIR = Path(__file__).resolve().parent
LLAMA_BIN_DIR = PROJECT_DIR / ".tools" / "llama.cpp-b13065"
PERPLEXITY_EXE = LLAMA_BIN_DIR / "llama-perplexity.exe"
TEST_FILE = PROJECT_DIR / "data" / "wikitext-2-raw-v1" / "test.txt"
RESULTS_DIR = PROJECT_DIR / "artifacts"
RESULTS_PATH = RESULTS_DIR / "perplexity.json"
MODEL_FILES = {
    "fp16": "qwen2.5-0.5b-instruct-fp16.gguf",
    "q8_0": "qwen2.5-0.5b-instruct-q8_0.gguf",
    "q4_k_m": "qwen2.5-0.5b-instruct-q4_k_m.gguf",
}
PPL_PATTERN = re.compile(r"Final estimate: PPL = ([0-9]+(?:\.[0-9]+)?)")


def parse_perplexity(output: str) -> float:
    match = PPL_PATTERN.search(output)
    if match is None:
        raise ValueError("llama-perplexity output did not contain a final PPL value.")
    return float(match.group(1))


def run_model(name: str, filename: str) -> dict[str, Any]:
    model_path = PROJECT_DIR / "models" / filename
    if not model_path.is_file():
        raise FileNotFoundError(f"GGUF model not found: {model_path}")

    command = [
        str(PERPLEXITY_EXE),
        "-m",
        str(model_path),
        "-f",
        str(TEST_FILE),
        "-c",
        "512",
        "-t",
        "8",
        "-tb",
        "8",
        "-ngl",
        "0",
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
    output = result.stdout + result.stderr
    log_path = RESULTS_DIR / f"perplexity-{name}.log"
    log_path.write_text(output, encoding="utf-8")
    if result.returncode != 0:
        raise RuntimeError(
            f"llama-perplexity failed for {name} with exit code "
            f"{result.returncode}; see {log_path}"
        )

    return {
        "name": name,
        "model_file": filename,
        "model_size_bytes": model_path.stat().st_size,
        "perplexity": parse_perplexity(output),
        "context_size": 512,
        "threads": 8,
        "dataset": "Salesforce/wikitext:wikitext-2-raw-v1:test",
        "dataset_revision": "b08601e04326c79dfdd32d625aee71d232d685c3",
        "dataset_rows": 4358,
        "llama_cpp_build": "b13065 (5bc3f57a4)",
    }


def main() -> None:
    if not PERPLEXITY_EXE.is_file():
        raise FileNotFoundError(f"llama-perplexity not found: {PERPLEXITY_EXE}")
    if not TEST_FILE.is_file():
        raise FileNotFoundError(f"WikiText-2 test file not found: {TEST_FILE}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    results = []
    for name, filename in MODEL_FILES.items():
        print(f"Running full WikiText-2 perplexity for {name}...", flush=True)
        results.append(run_model(name, filename))
        print(
            f"Completed {name}: PPL {results[-1]['perplexity']:.4f}",
            flush=True,
        )
    RESULTS_PATH.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    for result in results:
        print(
            f"{result['name']}: PPL {result['perplexity']:.4f}; "
            f"{result['model_size_bytes']:,} bytes"
        )
    print(f"Saved results to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
