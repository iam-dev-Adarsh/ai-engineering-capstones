from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any


def percentile(values: list[float], quantile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, math.ceil(quantile * len(ordered)) - 1)
    return ordered[index]


def analyze(
    path: Path, user_prefix: str | None = None
) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                timestamp = datetime.fromisoformat(record["timestamp"])
                if "status" not in record or "total_time_ms" not in record:
                    raise ValueError("missing status or total_time_ms")
            except (json.JSONDecodeError, KeyError, TypeError, ValueError) as error:
                raise ValueError(f"{path}:{line_number}: invalid request log: {error}") from error
            if user_prefix is not None and not str(record.get("user", "")).startswith(
                user_prefix
            ):
                continue
            minute = timestamp.replace(second=0, microsecond=0).isoformat()
            grouped[minute].append(record)

    output: list[dict[str, Any]] = []
    for minute, records in sorted(grouped.items()):
        latencies = [float(record["total_time_ms"]) for record in records]
        errors = sum(record["status"] != "success" for record in records)
        fallbacks = sum(bool(record.get("fallback")) for record in records)
        output.append(
            {
                "minute": minute,
                "requests": len(records),
                "p95_latency_ms": percentile(latencies, 0.95),
                "errors": errors,
                "error_rate": errors / len(records),
                "fallbacks": fallbacks,
            }
        )
    return output


def write_chart(rows: list[dict[str, Any]], output_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = [
        datetime.fromisoformat(row["minute"]).strftime("%H:%M") for row in rows
    ]
    fig, latency_axis = plt.subplots(figsize=(11, 5))
    error_axis = latency_axis.twinx()
    error_rates = [row["error_rate"] * 100 for row in rows]
    latency_axis.plot(
        labels,
        [row["p95_latency_ms"] for row in rows],
        color="#1f77b4",
        marker="o",
        label="p95 latency (ms)",
    )
    error_axis.plot(
        labels,
        error_rates,
        color="#d62728",
        marker="x",
        label="error rate (%)",
    )
    latency_axis.set_ylabel("p95 latency (ms)")
    error_axis.set_ylabel("error rate (%)")
    error_axis.set_ylim(0, max(1.0, max(error_rates) * 1.2))
    latency_axis.set_xlabel("UTC minute (HH:MM)")
    latency_axis.tick_params(axis="x", labelrotation=35)
    latency_axis.grid(True, alpha=0.25)
    latency_axis.legend(loc="upper left")
    error_axis.legend(loc="upper right")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build per-minute reliability metrics using only service JSONL logs."
    )
    parser.add_argument(
        "--log",
        type=Path,
        default=Path(__file__).parent / "artifacts" / "requests.jsonl",
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=Path(__file__).parent / "artifacts" / "per_minute_metrics.csv",
    )
    parser.add_argument(
        "--chart",
        type=Path,
        default=Path(__file__).parent / "artifacts" / "per_minute_metrics.png",
    )
    parser.add_argument(
        "--user-prefix",
        help="Limit analysis to matching user IDs (for example, 'dolly-').",
    )
    args = parser.parse_args()
    if not args.log.is_file():
        parser.error(f"Request log not found: {args.log}")
    rows = analyze(args.log, user_prefix=args.user_prefix)
    if not rows:
        parser.error(f"Request log contains no records: {args.log}")
    args.csv.parent.mkdir(parents=True, exist_ok=True)
    with args.csv.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(
            output,
            fieldnames=[
                "minute",
                "requests",
                "p95_latency_ms",
                "errors",
                "error_rate",
                "fallbacks",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)
    write_chart(rows, args.chart)
    print(f"Analyzed {sum(row['requests'] for row in rows)} JSONL records.")
    print(f"CSV: {args.csv}")
    print(f"Chart: {args.chart}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
