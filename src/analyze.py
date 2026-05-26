from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np


def _json_files(input_path: Path) -> list[Path]:
    if input_path.is_file():
        return [input_path]
    return sorted(
        path
        for path in input_path.rglob("*.json")
        if "manifest" not in path.stem and not path.stem.startswith("status_")
    )


def _cache_hit_rate(result: dict[str, Any]) -> float | None:
    metrics = result.get("per_request_metrics") or []
    ttfts = [
        float(item["ttft_ms"])
        for item in metrics
        if item.get("success") and item.get("ttft_ms") is not None
    ]
    if len(ttfts) < 4:
        return None
    values = np.array(ttfts, dtype=float)
    q1 = np.percentile(values, 25)
    q3 = np.percentile(values, 75)
    threshold = np.median(values) + 1.5 * (q3 - q1)
    return float(np.sum(values < threshold) / len(values))


def summarize_result(path: Path) -> dict[str, Any]:
    result = json.loads(path.read_text(encoding="utf-8"))
    aggregates = result.get("aggregates") or {}
    server_config = result.get("server_config") or {}
    benchmark_config = result.get("benchmark_config") or {}
    samples = result.get("gpu_samples") or []
    memory_values = [
        float(item["allocated_mb"]) / 1024
        for item in samples
        if isinstance(item, dict) and item.get("allocated_mb") is not None
    ]
    load_results = result.get("adapter_load_results") or []
    return {
        "file": str(path),
        "ok": result.get("ok"),
        "phase": result.get("phase") or path.stem.split("_")[0],
        "adapter_count": result.get("adapter_count"),
        "concurrency": result.get("concurrency"),
        "distribution": result.get("distribution"),
        "max_loras": server_config.get("max_loras"),
        "max_cpu_loras": server_config.get("max_cpu_loras"),
        "num_requests": benchmark_config.get("num_requests"),
        "warmup_requests": benchmark_config.get("warmup_requests"),
        "success_rate": aggregates.get("success_rate"),
        "throughput_tps": aggregates.get("throughput_tps"),
        "ttft_p50_ms": aggregates.get("ttft_p50_ms"),
        "ttft_p99_ms": aggregates.get("ttft_p99_ms"),
        "total_p50_ms": aggregates.get("total_p50_ms"),
        "total_p99_ms": aggregates.get("total_p99_ms"),
        "p99_p50_ratio": aggregates.get("p99_p50_ratio"),
        "peak_gpu_mem_gb": max(memory_values) if memory_values else None,
        "cache_hit_rate": _cache_hit_rate(result),
        "adapter_load_success_rate": (
            sum(1 for item in load_results if item.get("success")) / len(load_results)
            if load_results
            else None
        ),
        "error": result.get("error"),
    }


def analyze(input_path: Path, output_path: Path) -> None:
    rows = [summarize_result(path) for path in _json_files(input_path)]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "file",
        "ok",
        "phase",
        "adapter_count",
        "concurrency",
        "distribution",
        "max_loras",
        "max_cpu_loras",
        "num_requests",
        "warmup_requests",
        "success_rate",
        "throughput_tps",
        "ttft_p50_ms",
        "ttft_p99_ms",
        "total_p50_ms",
        "total_p99_ms",
        "p99_p50_ratio",
        "peak_gpu_mem_gb",
        "cache_hit_rate",
        "adapter_load_success_rate",
        "error",
    ]
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} rows to {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize multi-LoRA benchmark JSON files.")
    parser.add_argument("--input", type=Path, default=Path("results/throughput_raw"))
    parser.add_argument("--output", type=Path, default=Path("results/throughput_summary.csv"))
    args = parser.parse_args()
    analyze(args.input, args.output)


if __name__ == "__main__":
    main()
